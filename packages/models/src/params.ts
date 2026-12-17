import type { ArchitectureSpec } from './spec';

export type Component = 'embedding' | 'attention' | 'mlp' | 'norm' | 'head';

export const COMPONENTS: readonly Component[] = ['embedding', 'attention', 'mlp', 'norm', 'head'];

export type ComponentCounts = Record<Component, number>;

export interface ParameterCounts {
  components: ComponentCounts;
  /** Parameters in one transformer block. */
  perLayer: number;
  total: number;
  /** Everything except token, position and segment embeddings and an untied LM head. */
  nonEmbedding: number;
}

export function emptyCounts(): ComponentCounts {
  return { embedding: 0, attention: 0, mlp: 0, norm: 0, head: 0 };
}

function normSize(spec: ArchitectureSpec, width: number): number {
  return spec.norm === 'layernorm' && spec.bias.norm ? 2 * width : width;
}

/** Counts per block, split by component. */
export function layerCounts(spec: ArchitectureSpec): ComponentCounts {
  const { hiddenSize: h, heads, kvHeads, headDim: d, intermediateSize: i } = spec;
  const q = h * heads * d + (spec.bias.qkv ? heads * d : 0);
  const kv = 2 * (h * kvHeads * d + (spec.bias.qkv ? kvHeads * d : 0));
  const out = heads * d * h + (spec.bias.out ? h : 0);

  const matrices = spec.mlp === 'gated' ? 3 : 2;
  const mlpBias = spec.bias.mlp ? (spec.mlp === 'gated' ? 2 * i : i) + h : 0;

  let norm = 2 * normSize(spec, h);
  if (spec.qkNorm === 'head') norm += 2 * d;
  if (spec.qkNorm === 'full') norm += heads * d + kvHeads * d;

  return {
    embedding: 0,
    attention: q + kv + out,
    mlp: matrices * h * i + mlpBias,
    norm,
    head: 0,
  };
}

/** Counts parameters from the specification alone, without reading any weights. */
export function countParameters(spec: ArchitectureSpec): ParameterCounts {
  const { vocabSize, hiddenSize: h, embeddingSize: e } = spec;
  const layer = layerCounts(spec);
  const perLayer = layer.attention + layer.mlp + layer.norm;

  const tokens = vocabSize * e;
  const positions =
    spec.position === 'learned' ? (spec.contextLength + spec.positionOffset) * h : 0;
  const segments = spec.typeVocabSize * h;
  const projections = e !== h ? 2 * e * h : 0;
  const embeddingNorm = spec.embeddingNorm ? normSize(spec, h) : 0;

  const lmHead = spec.tiedEmbeddings || spec.stack === 'encoder' ? 0 : vocabSize * e;
  const pooler = spec.pooler ? h * h + h : 0;

  const components: ComponentCounts = {
    embedding: tokens + positions + segments + projections + embeddingNorm,
    attention: layer.attention * spec.layers,
    mlp: layer.mlp * spec.layers,
    norm: layer.norm * spec.layers + (spec.finalNorm ? normSize(spec, h) : 0),
    head: lmHead + pooler,
  };
  const total = Object.values(components).reduce((sum, value) => sum + value, 0);
  return {
    components,
    perLayer,
    total,
    nonEmbedding: total - tokens - positions - segments - lmHead,
  };
}

/** Formats a parameter count the way model names do: 124M, 1.1B. */
export function formatParameters(count: number): string {
  if (count >= 1e9) return `${trim(count / 1e9)}B`;
  if (count >= 1e6) return `${trim(count / 1e6)}M`;
  if (count >= 1e3) return `${trim(count / 1e3)}K`;
  return String(count);
}

function trim(value: number): string {
  const digits = value >= 100 ? 0 : value >= 10 ? 1 : 2;
  return Number(value.toFixed(digits)).toString();
}
