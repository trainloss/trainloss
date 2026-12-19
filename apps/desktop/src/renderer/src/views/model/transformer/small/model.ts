import type { ArchitectureSpec } from '@trainloss/models';
import type { NormRole } from '../detail';
import {
  activation as activate,
  add,
  addRow,
  attention,
  crossEntropy,
  gather,
  linear,
  multiply,
  norm,
  rotate,
  Tensor,
  type Activation,
  type Tape,
} from './tensor';

/**
 * A small transformer with the parts of a real one: the same kind of norm, attention,
 * MLP and position, in the same order, with the same number of layers. Only the sizes
 * are small: a vector of a few numbers, two heads, and a vocabulary of the tokens in one
 * text. It is what the pass's calculation is written with, so every number fits on screen.
 */

export type Style = 'pre' | 'post' | 'parallel' | 'sandwich';

export interface SmallShape {
  vocab: number;
  /** Numbers in each vector of the stream. */
  hidden: number;
  /** Width of the token table, when the model widens it to the stream (OPT-350M). */
  embedding: number;
  layers: number;
  heads: number;
  kvHeads: number;
  headDim: number;
  /** Hidden units in each MLP. */
  inner: number;
  gated: boolean;
  activation: Activation;
  norm: 'layer' | 'rms';
  eps: number;
  style: Style;
  positions: 'learned' | 'rotary' | 'none';
  /** Rows of the learned position table, and the row the first token reads. */
  positionRows: number;
  positionOffset: number;
  /** Numbers of each head that rotary embeddings turn. */
  rotaryDims: number;
  ropeTheta: number;
  qkNorm: 'none' | 'head' | 'full';
  bias: { qkv: boolean; o: boolean; mlp: boolean; norm: boolean };
  tied: boolean;
  segment: boolean;
  embeddingNorm: boolean;
  finalNorm: boolean;
  causal: boolean;
  windows: (number | null)[];
  /** What each score is multiplied by. */
  scale: number;
}

const ACTIVATIONS: Record<string, Activation> = {
  gelu: 'gelu',
  gelu_new: 'gelu_tanh',
  gelu_pytorch_tanh: 'gelu_tanh',
  gelu_fast: 'gelu_tanh',
  silu: 'silu',
  swish: 'silu',
  relu: 'relu',
  quick_gelu: 'quick_gelu',
};

/** How many heads the small model has: two, or one where the model has only one. */
export function smallHeads(spec: ArchitectureSpec): { heads: number; kvHeads: number } {
  const heads = Math.min(2, spec.heads);
  return { heads, kvHeads: spec.kvHeads < spec.heads ? 1 : heads };
}

/** The vector sizes worth trying, smallest first: each splits evenly into the heads. */
export function hiddenSizes(spec: ArchitectureSpec): number[] {
  const { heads } = smallHeads(spec);
  // A rotary turn works on pairs, so each head needs an even number of numbers.
  const step = heads * (spec.position === 'rotary' ? 2 : 1);
  const sizes = new Set<number>();
  for (const size of [2, 3, 4, 6, 8, 12, 16, 24, 32]) {
    const rounded = Math.ceil(size / step) * step;
    if (rounded <= 32) sizes.add(rounded);
  }
  return [...sizes].sort((a, b) => a - b);
}

/** The small model for `spec` with `hidden` numbers per vector and `vocab` tokens. */
export function smallShape(
  spec: ArchitectureSpec,
  hidden: number,
  vocab: number,
  tokens: number,
): SmallShape {
  const { heads, kvHeads } = smallHeads(spec);
  const headDim = hidden / heads;
  const ratio = spec.intermediateSize / Math.max(1, spec.hiddenSize);
  const style: Style = spec.parallelResidual
    ? 'parallel'
    : spec.normPlacement === 'pre'
      ? 'pre'
      : spec.normPlacement === 'post'
        ? 'post'
        : 'sandwich';
  const narrower = spec.embeddingSize < spec.hiddenSize;
  const rotaryDims =
    spec.position === 'rotary'
      ? Math.max(2, Math.min(headDim, 2 * Math.round((headDim * spec.rotaryFraction) / 2)))
      : 0;
  return {
    vocab,
    hidden,
    embedding: narrower ? Math.max(2, hidden / 2) : hidden,
    layers: spec.layers,
    heads,
    kvHeads,
    headDim,
    inner: Math.max(hidden, Math.round(hidden * ratio)),
    gated: spec.mlp === 'gated',
    activation: ACTIVATIONS[spec.activation] ?? 'gelu',
    norm: spec.norm === 'rmsnorm' ? 'rms' : 'layer',
    eps: spec.norm === 'rmsnorm' ? 1e-6 : 1e-5,
    style,
    positions: spec.position,
    positionRows: tokens + spec.positionOffset,
    positionOffset: spec.positionOffset,
    rotaryDims,
    ropeTheta: spec.ropeTheta ?? 10000,
    qkNorm: spec.qkNorm,
    bias: {
      qkv: spec.bias.qkv,
      o: spec.bias.out,
      mlp: spec.bias.mlp,
      norm: spec.norm !== 'rmsnorm',
    },
    tied: spec.tiedEmbeddings,
    segment: spec.typeVocabSize > 0,
    embeddingNorm: spec.embeddingNorm,
    finalNorm: spec.finalNorm,
    causal: spec.stack === 'decoder',
    windows: Array.from(
      { length: spec.layers },
      (_, layer) => spec.attentionWindows[layer] ?? null,
    ),
    scale: spec.modelType === 'gpt_neo' ? 1 : 1 / Math.sqrt(headDim),
  };
}

/** Where each norm of a layer sits: before each part, or after it. */
export function normRoles(style: Style): NormRole[] {
  return style === 'pre' || style === 'parallel'
    ? ['attention', 'mlp']
    : ['attentionOut', 'mlpOut'];
}

export interface NormParams {
  weight: Tensor;
  bias: Tensor | null;
}

export interface LayerParams {
  norms: Partial<Record<NormRole, NormParams>>;
  q: Tensor;
  qBias: Tensor | null;
  k: Tensor;
  kBias: Tensor | null;
  v: Tensor;
  vBias: Tensor | null;
  o: Tensor;
  oBias: Tensor | null;
  qNorm: Tensor | null;
  kNorm: Tensor | null;
  gate: Tensor | null;
  gateBias: Tensor | null;
  up: Tensor;
  upBias: Tensor | null;
  down: Tensor;
  downBias: Tensor | null;
}

/** Every weight of the small model, as views into one flat array. */
export interface Params {
  values: Float64Array;
  grads: Float64Array;
  embed: Tensor;
  position: Tensor | null;
  segment: Tensor | null;
  projectIn: Tensor | null;
  projectOut: Tensor | null;
  embeddingNorm: NormParams | null;
  layers: LayerParams[];
  finalNorm: NormParams | null;
  unembed: Tensor;
}

/** A seeded random source, so the same text always trains the same small model. */
export function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(next: () => number): number {
  const u = Math.max(next(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * next());
}

type Init = { kind: 'normal'; std: number } | { kind: 'ones' } | { kind: 'zeros' };

/** Lays out every weight in one flat array and fills them with seeded starting values. */
export function createParams(shape: SmallShape, seed: number): Params {
  const entries: { rows: number; cols: number; init: Init; set(tensor: Tensor): void }[] = [];
  let size = 0;
  const tensor = (rows: number, cols: number, init: Init) => {
    const holder: { tensor: Tensor | null } = { tensor: null };
    entries.push({ rows, cols, init, set: (value) => (holder.tensor = value) });
    size += rows * cols;
    return holder;
  };
  const { hidden, heads, kvHeads, headDim, inner } = shape;
  const resid = 1 / Math.sqrt(2 * shape.layers);
  const weight = (outputs: number, inputs: number, scale = 1) =>
    tensor(outputs, inputs, { kind: 'normal', std: scale / Math.sqrt(inputs) });
  const biasOf = (on: boolean, width: number) => (on ? tensor(1, width, { kind: 'zeros' }) : null);
  const normOf = (width: number) => ({
    weight: tensor(1, width, { kind: 'ones' }),
    bias: shape.norm === 'layer' ? tensor(1, width, { kind: 'zeros' }) : null,
  });

  const embed = tensor(shape.vocab, shape.embedding, { kind: 'normal', std: 0.5 });
  const position =
    shape.positions === 'learned'
      ? tensor(shape.positionRows, hidden, { kind: 'normal', std: 0.5 })
      : null;
  const segment = shape.segment ? tensor(1, hidden, { kind: 'normal', std: 0.5 }) : null;
  const projectIn = shape.embedding !== hidden ? weight(hidden, shape.embedding) : null;
  const projectOut = shape.embedding !== hidden ? weight(shape.embedding, hidden) : null;
  const embeddingNorm = shape.embeddingNorm ? normOf(hidden) : null;
  const layers = Array.from({ length: shape.layers }, () => ({
    norms: Object.fromEntries(normRoles(shape.style).map((role) => [role, normOf(hidden)])),
    q: weight(heads * headDim, hidden),
    qBias: biasOf(shape.bias.qkv, heads * headDim),
    k: weight(kvHeads * headDim, hidden),
    kBias: biasOf(shape.bias.qkv, kvHeads * headDim),
    v: weight(kvHeads * headDim, hidden),
    vBias: biasOf(shape.bias.qkv, kvHeads * headDim),
    o: weight(hidden, heads * headDim, resid),
    oBias: biasOf(shape.bias.o, hidden),
    qNorm:
      shape.qkNorm === 'none'
        ? null
        : tensor(1, shape.qkNorm === 'head' ? headDim : heads * headDim, { kind: 'ones' }),
    kNorm:
      shape.qkNorm === 'none'
        ? null
        : tensor(1, shape.qkNorm === 'head' ? headDim : kvHeads * headDim, { kind: 'ones' }),
    gate: shape.gated ? weight(inner, hidden) : null,
    gateBias: biasOf(shape.gated && shape.bias.mlp, inner),
    up: weight(inner, hidden),
    upBias: biasOf(shape.bias.mlp, inner),
    down: weight(hidden, inner, resid),
    downBias: biasOf(shape.bias.mlp, hidden),
  }));
  const finalNorm = shape.finalNorm ? normOf(hidden) : null;
  const unembed = shape.tied
    ? null
    : tensor(shape.vocab, shape.embedding, { kind: 'normal', std: 0.5 });

  const values = new Float64Array(size);
  const grads = new Float64Array(size);
  const next = random(seed);
  let offset = 0;
  for (const entry of entries) {
    const length = entry.rows * entry.cols;
    const data = values.subarray(offset, offset + length);
    const grad = grads.subarray(offset, offset + length);
    for (let i = 0; i < length; i += 1) {
      data[i] =
        entry.init.kind === 'ones'
          ? 1
          : entry.init.kind === 'zeros'
            ? 0
            : normal(next) * entry.init.std;
    }
    entry.set(new Tensor(entry.rows, entry.cols, data, grad));
    offset += length;
  }

  const get = (holder: { tensor: Tensor | null } | null) => (holder ? holder.tensor! : null);
  const getNorm = (holder: ReturnType<typeof normOf> | null): NormParams | null =>
    holder ? { weight: get(holder.weight)!, bias: get(holder.bias) } : null;
  return {
    values,
    grads,
    embed: get(embed)!,
    position: get(position),
    segment: get(segment),
    projectIn: get(projectIn),
    projectOut: get(projectOut),
    embeddingNorm: getNorm(embeddingNorm),
    layers: layers.map((layer) => ({
      norms: Object.fromEntries(
        Object.entries(layer.norms).map(([role, holder]) => [role, getNorm(holder)!]),
      ) as Partial<Record<NormRole, NormParams>>,
      q: get(layer.q)!,
      qBias: get(layer.qBias),
      k: get(layer.k)!,
      kBias: get(layer.kBias),
      v: get(layer.v)!,
      vBias: get(layer.vBias),
      o: get(layer.o)!,
      oBias: get(layer.oBias),
      qNorm: get(layer.qNorm),
      kNorm: get(layer.kNorm),
      gate: get(layer.gate),
      gateBias: get(layer.gateBias),
      up: get(layer.up)!,
      upBias: get(layer.upBias),
      down: get(layer.down)!,
      downBias: get(layer.downBias),
    })),
    finalNorm: getNorm(finalNorm),
    unembed: get(unembed) ?? get(embed)!,
  };
}

/** The cosines and sines of the rotary angles, [position × dims], halves repeated. */
export function rotaryAngles(
  shape: SmallShape,
  count: number,
): { cos: Float64Array; sin: Float64Array } {
  const dims = shape.rotaryDims;
  const half = dims / 2;
  const cos = new Float64Array(count * dims);
  const sin = new Float64Array(count * dims);
  for (let p = 0; p < count; p += 1) {
    for (let j = 0; j < half; j += 1) {
      const angle = p * shape.ropeTheta ** (-(2 * j) / dims);
      cos[p * dims + j] = cos[p * dims + j + half] = Math.cos(angle);
      sin[p * dims + j] = sin[p * dims + j + half] = Math.sin(angle);
    }
  }
  return { cos, sin };
}

export interface LayerRecord {
  input: Tensor;
  output: Tensor;
  skipped: boolean;
  norms: Partial<Record<NormRole, { input: Tensor; output: Tensor }>>;
  /** What the query, key and value projections read. */
  attentionIn: Tensor;
  q: Tensor;
  k: Tensor;
  v: Tensor;
  qNormed: Tensor | null;
  kNormed: Tensor | null;
  /** The query and keys as they are dotted, after any norm and turn. */
  qDot: Tensor;
  kDot: Tensor;
  scores: Float64Array;
  probs: Float64Array;
  mixed: Tensor;
  attentionOut: Tensor;
  mid: Tensor | null;
  mlpIn: Tensor;
  gate: Tensor | null;
  up: Tensor;
  act: Tensor;
  product: Tensor | null;
  mlpOut: Tensor;
  silenced: number[];
}

export interface Forward {
  tokens: Tensor;
  projected: Tensor | null;
  sum: Tensor;
  /** The stream: the embedding, then the output of each layer. */
  stream: Tensor[];
  layers: LayerRecord[];
  normed: Tensor | null;
  narrowed: Tensor | null;
  logits: Tensor;
}

export interface Ablation {
  skip: ReadonlySet<number>;
  /** Small-model heads switched off, by layer. */
  heads: ReadonlyMap<number, ReadonlySet<number>>;
}

export const NO_ABLATION: Ablation = { skip: new Set(), heads: new Map() };

/** Runs ids through the small model, keeping every number on the way. */
export function forward(
  tape: Tape | null,
  shape: SmallShape,
  params: Params,
  ids: readonly number[],
  ablation: Ablation = NO_ABLATION,
): Forward {
  const n = ids.length;
  const tokens = gather(tape, params.embed, ids);
  const projected = params.projectIn ? linear(tape, tokens, params.projectIn, null) : null;
  let sum = projected ?? tokens;
  if (params.position) {
    const rows = ids.map((_, position) => position + shape.positionOffset);
    sum = add(tape, sum, gather(tape, params.position, rows));
  }
  if (params.segment) sum = addRow(tape, sum, params.segment);
  const normOf = (x: Tensor, at: NormParams) =>
    norm(tape, x, at.weight, at.bias, shape.norm, shape.eps);
  let h = params.embeddingNorm ? normOf(sum, params.embeddingNorm) : sum;
  const stream = [h];
  const layers: LayerRecord[] = [];
  const angles = shape.positions === 'rotary' ? rotaryAngles(shape, n) : null;

  shape.windows.forEach((window, index) => {
    const p = params.layers[index]!;
    const input = h;
    const silenced = ablation.heads.get(index) ?? new Set<number>();
    const norms: LayerRecord['norms'] = {};
    const normed = (role: NormRole, x: Tensor) => {
      const output = normOf(x, p.norms[role]!);
      norms[role] = { input: x, output };
      return output;
    };
    const sees = (query: number, key: number) =>
      (!shape.causal || key <= query) && (window === null || query - key < window);
    const attend = (x: Tensor) => {
      const q = linear(tape, x, p.q, p.qBias);
      const k = linear(tape, x, p.k, p.kBias);
      const v = linear(tape, x, p.v, p.vBias);
      let qNormed: Tensor | null = null;
      let kNormed: Tensor | null = null;
      if (p.qNorm && p.kNorm) {
        const group = shape.qkNorm === 'head' ? shape.headDim : undefined;
        qNormed = norm(tape, q, p.qNorm, null, 'rms', shape.eps, group ?? q.cols);
        kNormed = norm(tape, k, p.kNorm, null, 'rms', shape.eps, group ?? k.cols);
      }
      let qDot = qNormed ?? q;
      let kDot = kNormed ?? k;
      if (angles) {
        qDot = rotate(
          tape,
          qDot,
          shape.heads,
          shape.headDim,
          shape.rotaryDims,
          angles.cos,
          angles.sin,
        );
        kDot = rotate(
          tape,
          kDot,
          shape.kvHeads,
          shape.headDim,
          shape.rotaryDims,
          angles.cos,
          angles.sin,
        );
      }
      const result = attention(tape, qDot, kDot, v, shape, sees, silenced);
      const out = linear(tape, result.mixed, p.o, p.oBias);
      return { x, q, k, v, qNormed, kNormed, qDot, kDot, ...result, out };
    };
    const mlp = (y: Tensor) => {
      if (p.gate) {
        const gate = linear(tape, y, p.gate, p.gateBias);
        const up = linear(tape, y, p.up, p.upBias);
        const act = activate(tape, gate, shape.activation);
        const product = multiply(tape, act, up);
        return { y, gate, up, act, product, out: linear(tape, product, p.down, p.downBias) };
      }
      const up = linear(tape, y, p.up, p.upBias);
      const act = activate(tape, up, shape.activation);
      return { y, gate: null, up, act, product: null, out: linear(tape, act, p.down, p.downBias) };
    };

    if (ablation.skip.has(index)) {
      stream.push(h);
      layers.push(skippedRecord(h));
      return;
    }
    let a: ReturnType<typeof attend>;
    let m: ReturnType<typeof mlp>;
    let mid: Tensor | null;
    let output: Tensor;
    switch (shape.style) {
      case 'pre': {
        a = attend(normed('attention', input));
        mid = add(tape, input, a.out);
        m = mlp(normed('mlp', mid));
        output = add(tape, mid, m.out);
        break;
      }
      case 'parallel': {
        a = attend(normed('attention', input));
        m = mlp(normed('mlp', input));
        mid = null;
        output = add(tape, add(tape, input, a.out), m.out);
        break;
      }
      case 'post': {
        a = attend(input);
        mid = normed('attentionOut', add(tape, input, a.out));
        m = mlp(mid);
        output = normed('mlpOut', add(tape, mid, m.out));
        break;
      }
      case 'sandwich': {
        a = attend(input);
        mid = add(tape, input, normed('attentionOut', a.out));
        m = mlp(mid);
        output = add(tape, mid, normed('mlpOut', m.out));
        break;
      }
    }
    layers.push({
      input,
      output,
      skipped: false,
      norms,
      attentionIn: a.x,
      q: a.q,
      k: a.k,
      v: a.v,
      qNormed: a.qNormed,
      kNormed: a.kNormed,
      qDot: a.qDot,
      kDot: a.kDot,
      scores: a.scores,
      probs: a.probs,
      mixed: a.mixed,
      attentionOut: a.out,
      mid,
      mlpIn: m.y,
      gate: m.gate,
      up: m.up,
      act: m.act,
      product: m.product,
      mlpOut: m.out,
      silenced: [...silenced].sort((x, y) => x - y),
    });
    h = output;
    stream.push(h);
  });

  const normed = params.finalNorm ? normOf(h, params.finalNorm) : null;
  const narrowed = params.projectOut ? linear(tape, normed ?? h, params.projectOut, null) : null;
  const logits = linear(tape, narrowed ?? normed ?? h, params.unembed, null);
  return { tokens, projected, sum, stream, layers, normed, narrowed, logits };
}

function skippedRecord(h: Tensor): LayerRecord {
  return { input: h, output: h, skipped: true } as LayerRecord;
}

/** The loss of a lesson: −log p of each token it should predict, averaged over all of them. */
export function lessonLoss(
  tape: Tape | null,
  shape: SmallShape,
  params: Params,
  lesson: Lesson,
): { loss: Tensor; passes: Forward[] } {
  const passes: Forward[] = [];
  const count = lesson.reduce(
    (sum, example) => sum + example.targets.filter((target) => target !== null).length,
    0,
  );
  let loss: Tensor | null = null;
  for (const example of lesson) {
    const pass = forward(tape, shape, params, example.ids);
    passes.push(pass);
    const part = crossEntropy(tape, pass.logits, example.targets, Math.max(1, count));
    loss = loss ? add(tape, loss, part) : part;
  }
  if (!loss) throw new Error('A lesson needs an example');
  return { loss, passes };
}

/** What the small model learns from: token ids and, per position, the token it should predict. */
export type Lesson = { ids: number[]; targets: (number | null)[] }[];
