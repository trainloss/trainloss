/**
 * A normalized description of a transformer, read from a Hugging Face `config.json`.
 * Each model family names the same ideas differently; this module maps them to one shape
 * so that parameter counts and the 3D views work the same way for every family.
 */

export type ModelConfig = Record<string, unknown>;

export interface ArchitectureSpec {
  /** The `model_type` from the configuration. */
  modelType: string;
  /** False when the model type is unknown and only the common keys were read. */
  recognized: boolean;
  stack: 'decoder' | 'encoder';
  vocabSize: number;
  hiddenSize: number;
  /** Width of the token embeddings when it differs from the hidden size (OPT-350M). */
  embeddingSize: number;
  layers: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  intermediateSize: number;
  /** Gated MLPs (SwiGLU, GeGLU) have three matrices instead of two. */
  mlp: 'standard' | 'gated';
  activation: string;
  norm: 'layernorm' | 'rmsnorm';
  /**
   * Where each block normalizes. `pre`: before each sublayer (GPT-2, Llama). `post`:
   * after the residual add (BERT, OPT-350M). `output`: on the sublayer output before
   * the residual add (OLMo 2).
   */
  normPlacement: 'pre' | 'post' | 'output';
  /** Separate normalization of queries and keys (Qwen3, OLMo 2). */
  qkNorm: 'none' | 'head' | 'full';
  position: 'learned' | 'rotary' | 'none';
  /** Share of each head's dimensions that rotary embeddings rotate. */
  rotaryFraction: number;
  ropeTheta: number | null;
  contextLength: number;
  /** Rows in the learned position table beyond the context length (OPT adds 2). */
  positionOffset: number;
  tiedEmbeddings: boolean;
  /** Attention and MLP read the same input and add to the residual together (GPT-NeoX). */
  parallelResidual: boolean;
  bias: { qkv: boolean; out: boolean; mlp: boolean; norm: boolean };
  /** Segment embeddings (BERT). Zero when absent. */
  typeVocabSize: number;
  /** Attention span per layer. Null means every earlier token (or every token for encoders). */
  attentionWindows: (number | null)[];
  embeddingNorm: boolean;
  finalNorm: boolean;
  pooler: boolean;
}

function num(config: ModelConfig, ...keys: string[]): number | undefined {
  for (const key of keys) {
    const value = config[key];
    if (typeof value === 'number' && Number.isFinite(value)) return value;
  }
  return undefined;
}

function bool(config: ModelConfig, key: string): boolean | undefined {
  const value = config[key];
  return typeof value === 'boolean' ? value : undefined;
}

function str(config: ModelConfig, ...keys: string[]): string | undefined {
  for (const key of keys) {
    const value = config[key];
    if (typeof value === 'string') return value;
  }
  return undefined;
}

function required(value: number | undefined, name: string): number {
  if (value === undefined) throw new Error(`The configuration has no ${name}`);
  return value;
}

/** Reads the keys most families share. Family-specific code then overrides fields. */
function common(config: ModelConfig): ArchitectureSpec {
  // T5 and its kind have two stacks and cross-attention, which one stack cannot describe.
  if (bool(config, 'is_encoder_decoder')) {
    throw new Error('TrainLoss has no description of encoder-decoder models');
  }
  const hiddenSize = required(
    num(config, 'hidden_size', 'n_embd', 'd_model', 'dim'),
    'hidden size',
  );
  const layers = required(
    num(config, 'num_hidden_layers', 'n_layer', 'num_layers', 'n_layers'),
    'layer count',
  );
  const heads = required(
    num(config, 'num_attention_heads', 'n_head', 'num_heads', 'n_heads'),
    'attention head count',
  );
  const kvHeads = num(config, 'num_key_value_heads', 'n_kv_heads') ?? heads;
  const activation =
    str(config, 'hidden_act', 'activation_function', 'hidden_activation') ?? 'gelu';
  return {
    modelType: str(config, 'model_type') ?? 'unknown',
    recognized: false,
    stack: 'decoder',
    vocabSize: required(num(config, 'vocab_size'), 'vocabulary size'),
    hiddenSize,
    embeddingSize: hiddenSize,
    layers,
    heads,
    kvHeads,
    headDim: num(config, 'head_dim') ?? hiddenSize / heads,
    intermediateSize:
      num(config, 'intermediate_size', 'n_inner', 'ffn_dim', 'd_ff', 'ffn_hidden_size') ??
      4 * hiddenSize,
    mlp: 'standard',
    activation,
    norm: 'layernorm',
    normPlacement: 'pre',
    qkNorm: 'none',
    position: 'learned',
    rotaryFraction: 0,
    ropeTheta: null,
    contextLength: num(config, 'max_position_embeddings', 'n_positions', 'n_ctx') ?? 0,
    positionOffset: 0,
    tiedEmbeddings: bool(config, 'tie_word_embeddings') ?? true,
    parallelResidual: false,
    bias: { qkv: true, out: true, mlp: true, norm: true },
    typeVocabSize: 0,
    attentionWindows: Array.from({ length: layers }, () => null),
    embeddingNorm: false,
    finalNorm: true,
    pooler: false,
  };
}

/** Llama and the families that copied its layout (Mistral, Qwen, OLMo 2, SmolLM). */
function llamaLike(config: ModelConfig, spec: ArchitectureSpec): ArchitectureSpec {
  const attentionBias = bool(config, 'attention_bias') ?? false;
  const window =
    bool(config, 'use_sliding_window') === false ? undefined : num(config, 'sliding_window');
  return {
    ...spec,
    recognized: true,
    mlp: 'gated',
    norm: 'rmsnorm',
    position: 'rotary',
    rotaryFraction: 1,
    ropeTheta: num(config, 'rope_theta') ?? 10000,
    tiedEmbeddings: bool(config, 'tie_word_embeddings') ?? false,
    bias: {
      qkv: attentionBias,
      out: attentionBias,
      mlp: bool(config, 'mlp_bias') ?? false,
      norm: false,
    },
    attentionWindows:
      window !== undefined && window < spec.contextLength
        ? spec.attentionWindows.map(() => window)
        : spec.attentionWindows,
  };
}

const FAMILIES: Record<string, (config: ModelConfig, spec: ArchitectureSpec) => ArchitectureSpec> =
  {
    gpt2: (_config, spec) => ({ ...spec, recognized: true, tiedEmbeddings: true }),

    // GPT-1 normalizes after each residual add and has no final norm.
    'openai-gpt': (config, spec) => ({
      ...spec,
      recognized: true,
      activation: str(config, 'afn') ?? spec.activation,
      normPlacement: 'post',
      finalNorm: false,
      tiedEmbeddings: true,
    }),

    gpt_neo: (config, spec) => {
      const window = num(config, 'window_size') ?? 256;
      const types = Array.isArray(config['attention_layers']) ? config['attention_layers'] : [];
      return {
        ...spec,
        recognized: true,
        tiedEmbeddings: true,
        bias: { qkv: false, out: true, mlp: true, norm: true },
        attentionWindows: spec.attentionWindows.map((_, layer) =>
          types[layer] === 'local' ? window : null,
        ),
      };
    },

    gpt_neox: (config, spec) => ({
      ...spec,
      recognized: true,
      position: 'rotary',
      rotaryFraction: num(config, 'rotary_pct') ?? 1,
      ropeTheta: num(config, 'rotary_emb_base', 'rope_theta') ?? 10000,
      tiedEmbeddings: bool(config, 'tie_word_embeddings') ?? false,
      parallelResidual: bool(config, 'use_parallel_residual') ?? true,
    }),

    opt: (config, spec) => {
      const preNorm = bool(config, 'do_layer_norm_before') ?? true;
      const bias = bool(config, 'enable_bias') ?? true;
      return {
        ...spec,
        recognized: true,
        embeddingSize: num(config, 'word_embed_proj_dim') ?? spec.hiddenSize,
        normPlacement: preNorm ? 'pre' : 'post',
        finalNorm: preNorm,
        positionOffset: 2,
        tiedEmbeddings: true,
        bias: { qkv: bias, out: bias, mlp: bias, norm: true },
      };
    },

    bert: (config, spec) => ({
      ...spec,
      recognized: true,
      stack: 'encoder',
      normPlacement: 'post',
      typeVocabSize: num(config, 'type_vocab_size') ?? 2,
      embeddingNorm: true,
      finalNorm: false,
      pooler: true,
    }),

    llama: llamaLike,
    mistral: llamaLike,
    qwen2: (config, spec) => {
      const llama = llamaLike(config, spec);
      // Qwen2 always has query, key and value biases and no output bias.
      return { ...llama, bias: { ...llama.bias, qkv: true, out: false } };
    },
    qwen3: (config, spec) => ({ ...llamaLike(config, spec), qkNorm: 'head' }),
    olmo2: (config, spec) => ({
      ...llamaLike(config, spec),
      normPlacement: 'output',
      qkNorm: 'full',
    }),
  };

export function specFromConfig(config: ModelConfig): ArchitectureSpec {
  const spec = common(config);
  const family = FAMILIES[spec.modelType];
  return family ? family(config, spec) : spec;
}

export function isRecognizedModelType(modelType: string): boolean {
  return Object.prototype.hasOwnProperty.call(FAMILIES, modelType);
}

const ACTIVATION_NAMES: Record<string, string> = {
  gelu: 'GELU',
  gelu_new: 'GELU (tanh)',
  gelu_pytorch_tanh: 'GELU (tanh)',
  gelu_fast: 'GELU (fast)',
  relu: 'ReLU',
  silu: 'SiLU',
  swish: 'SiLU',
};

/** The activation as papers name it, including the gate for gated MLPs. */
export function activationLabel(spec: ArchitectureSpec): string {
  const name = ACTIVATION_NAMES[spec.activation] ?? spec.activation;
  if (spec.mlp !== 'gated') return name;
  if (name === 'SiLU') return 'SwiGLU';
  if (name.startsWith('GELU')) return 'GeGLU';
  return `Gated ${name}`;
}

export function attentionLabel(spec: ArchitectureSpec): string {
  if (spec.kvHeads === spec.heads) return 'Multi-head';
  if (spec.kvHeads === 1) return 'Multi-query';
  return 'Grouped-query';
}
