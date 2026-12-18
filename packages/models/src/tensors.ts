import { emptyCounts, type Component, type ComponentCounts } from './params';
import type { ArchitectureSpec } from './spec';

export interface TensorEntry {
  name: string;
  shape: number[];
  dtype: string;
}

export type TensorRoleName =
  | 'token'
  | 'position'
  | 'segment'
  | 'projection'
  | 'q'
  | 'k'
  | 'v'
  | 'qkv'
  | 'o'
  | 'q_norm'
  | 'k_norm'
  | 'up'
  | 'gate'
  | 'down'
  | 'up_gate'
  | 'attention_norm'
  | 'mlp_norm'
  | 'embedding_norm'
  | 'final_norm'
  | 'lm_head'
  | 'pooler'
  | 'pretraining_head'
  | 'unknown';

export interface TensorRole {
  component: Component | 'other';
  /** Block index, or null for tensors outside the blocks. */
  layer: number | null;
  role: TensorRoleName;
  /** True for the bias vector of a weight. */
  isBias: boolean;
}

const LAYER_PATTERN = /(?:^|\.)(?:h|layers|layer|blocks|block)\.(\d+)\.(.+)$/;

/**
 * Non-trainable tensors that some checkpoints store next to the weights: causal masks
 * and rotary frequency tables.
 */
const BUFFER_PATTERN =
  /(?:^|\.)(?:attn\.bias|attn\.masked_bias|attention\.bias|attention\.masked_bias|rotary_emb\.inv_freq|inv_freq|position_ids)$/;

export function isBuffer(name: string): boolean {
  return BUFFER_PATTERN.test(name);
}

const isNorm = (name: string) => /(?:norm|ln_\d|ln_f|layernorm)/i.test(name);

function attentionRole(rest: string): TensorRoleName | null {
  if (/(?:^|\.)q_norm\b/.test(rest)) return 'q_norm';
  if (/(?:^|\.)k_norm\b/.test(rest)) return 'k_norm';
  if (!/(?:attn|attention)/.test(rest)) return null;
  if (/(?:c_attn|query_key_value|qkv|wqkv)/i.test(rest)) return 'qkv';
  if (/(?:q_proj|\.query\b|\.wq\b|q_lin)/.test(rest)) return 'q';
  if (/(?:k_proj|\.key\b|\.wk\b|k_lin)/.test(rest)) return 'k';
  if (/(?:v_proj|\.value\b|\.wv\b|v_lin)/.test(rest)) return 'v';
  if (/(?:o_proj|out_proj|c_proj|\.dense\b|\.wo\b|out_lin)/.test(rest)) return 'o';
  return null;
}

function mlpRole(rest: string): TensorRoleName | null {
  if (/(?:gate_up_proj)/.test(rest)) return 'up_gate';
  if (/(?:gate_proj|\.w1\b)/.test(rest)) return 'gate';
  if (
    /(?:up_proj|c_fc|dense_h_to_4h|(?:^|\.)fc1\b|fc_in|intermediate\.dense|\.w3\b|lin1)/.test(rest)
  ) {
    return 'up';
  }
  if (
    /(?:down_proj|mlp\.c_proj|dense_4h_to_h|(?:^|\.)fc2\b|fc_out|(?:^|\.)output\.dense|\.w2\b|lin2)/.test(
      rest,
    )
  ) {
    return 'down';
  }
  return null;
}

function blockNormRole(rest: string, spec?: ArchitectureSpec): TensorRoleName {
  // In OLMo 2 this norm follows attention; in Llama it precedes the MLP.
  if (/post_attention_layernorm/.test(rest)) {
    return spec?.normPlacement === 'output' ? 'attention_norm' : 'mlp_norm';
  }
  if (
    /(?:ln_1|input_layernorm|attention_norm|attn_norm|norm1|self_attn_layer_norm|attention)/.test(
      rest,
    )
  ) {
    return 'attention_norm';
  }
  return 'mlp_norm';
}

/** Works out what a tensor is from its name. */
export function classifyTensor(name: string, spec?: ArchitectureSpec): TensorRole {
  const isBias = /\.(?:bias|beta)$/.test(name);
  if (isBuffer(name)) return { component: 'other', layer: null, role: 'unknown', isBias: false };

  const match = LAYER_PATTERN.exec(name);
  if (match) {
    const layer = Number(match[1]);
    const rest = match[2] ?? '';
    const attention = attentionRole(rest);
    if (attention === 'q_norm' || attention === 'k_norm') {
      return { component: 'norm', layer, role: attention, isBias };
    }
    if (isNorm(rest)) return { component: 'norm', layer, role: blockNormRole(rest, spec), isBias };
    if (attention) return { component: 'attention', layer, role: attention, isBias };
    const mlp = mlpRole(rest);
    if (mlp) return { component: 'mlp', layer, role: mlp, isBias };
    return { component: 'other', layer, role: 'unknown', isBias };
  }

  const role = (component: Component, roleName: TensorRoleName): TensorRole => ({
    component,
    layer: null,
    role: roleName,
    isBias,
  });
  if (/(?:^|\.)cls\./.test(name) || /^(?:cls|classifier|score)\./.test(name)) {
    return role('head', 'pretraining_head');
  }
  if (/(?:lm_head|embed_out|output\.weight$)/.test(name)) return role('head', 'lm_head');
  if (/pooler/.test(name)) return role('head', 'pooler');
  if (/(?:wpe|embed_positions|position_embeddings|positions_embed)/.test(name))
    return role('embedding', 'position');
  if (/token_type_embeddings/.test(name)) return role('embedding', 'segment');
  if (/(?:wte|embed_tokens|embed_in|word_embeddings|tok_embeddings|tokens_embed)/.test(name)) {
    return role('embedding', 'token');
  }
  if (/(?:project_in|project_out)/.test(name)) return role('embedding', 'projection');
  if (isNorm(name)) {
    return /embeddings/.test(name)
      ? role('embedding', 'embedding_norm')
      : role('norm', 'final_norm');
  }
  return { component: 'other', layer: null, role: 'unknown', isBias };
}

export function elementCount(shape: readonly number[]): number {
  return shape.reduce((product, size) => product * size, 1);
}

export interface TensorSummary {
  components: ComponentCounts & { other: number };
  perLayer: number[];
  total: number;
  /** Elements in stored buffers such as causal masks, which are not parameters. */
  bufferElements: number;
  /** Names of tensors stored twice because the LM head shares the embedding matrix. */
  duplicates: string[];
}

/** Counts the parameters actually stored in a checkpoint. */
export function summarizeTensors(
  tensors: readonly TensorEntry[],
  spec?: ArchitectureSpec,
): TensorSummary {
  const components = { ...emptyCounts(), other: 0 };
  const perLayer: number[] = [];
  let bufferElements = 0;
  const duplicates: string[] = [];

  const tokenEmbedding = tensors.find(
    (tensor) => classifyTensor(tensor.name, spec).role === 'token' && !tensor.name.endsWith('bias'),
  );

  for (const tensor of tensors) {
    const count = elementCount(tensor.shape);
    if (isBuffer(tensor.name)) {
      bufferElements += count;
      continue;
    }
    const role = classifyTensor(tensor.name, spec);
    if (
      role.role === 'lm_head' &&
      !role.isBias &&
      spec?.tiedEmbeddings &&
      tokenEmbedding &&
      tokenEmbedding.shape.join('x') === tensor.shape.join('x')
    ) {
      duplicates.push(tensor.name);
      continue;
    }
    components[role.component] += count;
    if (role.layer !== null) perLayer[role.layer] = (perLayer[role.layer] ?? 0) + count;
  }

  const total = Object.values(components).reduce((sum, value) => sum + value, 0);
  return {
    components,
    perLayer: Array.from(perLayer, (value) => value ?? 0),
    total,
    bufferElements,
    duplicates,
  };
}

/**
 * GPT-1 and GPT-2 checkpoints store linear weights as [in, out] (Conv1D) instead of
 * PyTorch's [out, in]. Views that draw rows as output units need to know.
 */
export function storesInputFirst(spec: ArchitectureSpec, role: TensorRole): boolean {
  return (
    (spec.modelType === 'gpt2' || spec.modelType === 'openai-gpt') &&
    (role.component === 'attention' || role.component === 'mlp')
  );
}
