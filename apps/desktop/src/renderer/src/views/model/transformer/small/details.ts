import type { InferenceTrace } from '../../inference';
import type {
  AttentionDetail,
  EmbeddingDetail,
  LayerDetail,
  Loaded,
  MlpDetail,
  Need,
  NormDetail,
  NormRole,
  OutputDetail,
  WeightSlice,
} from '../detail';
import { needKey } from '../detail';
import type { SmallText } from './lesson';
import {
  createParams,
  forward,
  lessonLoss,
  rotaryAngles,
  type Ablation,
  type Forward,
  type LayerParams,
  type NormParams,
  type Params,
  type SmallShape,
} from './model';
import { linear, logSumExp, norm, type Tensor } from './tensor';
import type { Trained } from './train';

/**
 * The small model at one step of its training, run on the text: the same records the
 * engine makes of the full model, so the calculations are written from them the same way.
 */

export interface SmallPass {
  shape: SmallShape;
  text: SmallText;
  params: Params;
  run: Forward;
  /** The training step of the weights. */
  step: number;
  /** The loss on what it learned, and each target's probability that makes it up. */
  loss: { value: number; terms: { target: number; prob: number }[] };
  /** How far the weights are from where training ended. */
  distance: number;
  /**
   * What the model would predict if it stopped at each point of the stream: per state (0
   * the embedding, n the output of layer n) and position, each token's probability.
   */
  readout: Float64Array[][];
  /** Per position, the token it was trained to predict there; null where there is none. */
  targets: (number | null)[];
  /** The next token after the text with the weights training ended with. */
  trained: { step: number; id: number; prob: number } | null;
  trace: InferenceTrace;
}

const NEXT = 10;
let traces = 0;

function softmax(row: ArrayLike<number>): Float64Array {
  const total = logSumExp(row);
  return Float64Array.from(row, (value) => Math.exp(value - total));
}

/** Each point of the stream read out through the output, as the last layer's output is. */
function readOut(shape: SmallShape, params: Params, run: Forward): Float64Array[][] {
  return run.stream.map((h) => {
    const { finalNorm, projectOut } = params;
    const normed = finalNorm
      ? norm(null, h, finalNorm.weight, finalNorm.bias, shape.norm, shape.eps)
      : h;
    const narrowed = projectOut ? linear(null, normed, projectOut, null) : normed;
    const logits = linear(null, narrowed, params.unembed, null);
    return Array.from({ length: h.rows }, (_, position) => softmax(logits.row(position)));
  });
}

/** The likeliest token after the last one, leaving out the token that hides others. */
function nextAfter(run: Forward, text: SmallText): { id: number; prob: number } | null {
  const probs = softmax(run.logits.row(text.ids.length - 1));
  let best: number | null = null;
  probs.forEach((prob, id) => {
    if (id !== text.mask && (best === null || prob > probs[best]!)) best = id;
  });
  return best === null ? null : { id: best, prob: probs[best]! };
}

/** The small model with the weights it had at `snapshot`, run on the text. */
export function smallPass(
  trained: Trained,
  text: SmallText,
  snapshot: number,
  base: InferenceTrace,
  ablation: Ablation,
): SmallPass {
  const { shape } = trained;
  const at = trained.snapshots[Math.min(snapshot, trained.snapshots.length - 1)]!;
  const params = createParams(shape, 0);
  params.values.set(at.values);
  const run = forward(null, shape, params, text.ids, ablation);
  const evaluated = lessonLoss(null, shape, params, text.lesson);
  const terms = text.lesson.flatMap((example, e) =>
    example.targets.flatMap((target, i) => {
      if (target === null) return [];
      const row = evaluated.passes[e]!.logits.row(i);
      return [{ target, prob: Math.exp(row[target]! - logSumExp(row)) }];
    }),
  );
  const end = trained.snapshots[trained.snapshots.length - 1]!;
  const last = end.values;
  let distance = 0;
  for (let i = 0; i < last.length; i += 1) distance += (at.values[i]! - last[i]!) ** 2;
  let finalRun = run;
  if (end !== at) {
    const finalParams = createParams(shape, 0);
    finalParams.values.set(last);
    finalRun = forward(null, shape, finalParams, text.ids, ablation);
  }
  const finalNext = shape.causal ? nextAfter(finalRun, text) : null;

  const n = text.ids.length;
  const logits = run.logits.row(n - 1);
  const logTotal = logSumExp(logits);
  const order = Array.from(logits.keys()).sort((a, b) => logits[b]! - logits[a]!);
  traces += 1;
  const trace: InferenceTrace = {
    ...base,
    id: -traces,
    dtype: 'float64',
    tokens: base.tokens.map((token, i) => ({ id: text.ids[i]!, text: token.text })),
    layerCount: shape.layers,
    headCount: shape.heads,
    lens: null,
    next: shape.causal
      ? order
          .filter((id) => id !== text.mask)
          .slice(0, NEXT)
          .map((id) => ({ id, prob: Math.exp(logits[id]! - logTotal), logit: logits[id]! }))
      : null,
    texts: new Map(text.vocab.map((entry, id) => [id, entry.text])),
    cached: false,
    untrained: false,
    adapted: null,
    hiddenSize: shape.hidden,
    sampleDims: 0,
    residualSample: null,
    embeddingSample: null,
    parts: null,
  };
  return {
    shape,
    text,
    params,
    run,
    step: at.step,
    loss: { value: evaluated.loss.data[0]!, terms },
    distance: Math.sqrt(distance),
    readout: readOut(shape, params, run),
    targets: shape.causal
      ? (text.lesson[0]?.targets ?? text.ids.map(() => null))
      : text.ids.map(() => null),
    trained: finalNext ? { step: end.step, ...finalNext } : null,
    trace,
  };
}

const f32 = (values: ArrayLike<number>) => Float32Array.from(values);

function rows(tensor: Tensor, count: number): Float32Array {
  return f32(tensor.data.subarray(0, count * tensor.cols));
}

function normDetail(
  pass: SmallPass,
  at: NormParams,
  input: ArrayLike<number>,
  output: ArrayLike<number>,
  kind: 'rms' | 'layer' = pass.shape.norm,
  count?: number,
): NormDetail {
  return {
    kind,
    input: f32(input),
    output: f32(output),
    weight: f32(at.weight.data),
    bias: at.bias ? f32(at.bias.data) : null,
    eps: pass.shape.eps,
    matches: true,
    ...(count !== undefined ? { rows: count } : {}),
  };
}

function embeddingDetail(pass: SmallPass, position: number): EmbeddingDetail {
  const { params, run, shape, text } = pass;
  const id = text.ids[position]!;
  const parts: EmbeddingDetail['parts'] = [
    { name: 'token', index: id, row: f32(params.embed.row(id)) },
  ];
  if (params.position) {
    const index = position + shape.positionOffset;
    parts.push({ name: 'position', index, row: f32(params.position.row(index)) });
  }
  if (params.segment) parts.push({ name: 'segment', index: 0, row: f32(params.segment.data) });
  return {
    position,
    id,
    parts,
    projected: run.projected ? f32(run.projected.row(position)) : null,
    sum: f32(run.sum.row(position)),
    norm: params.embeddingNorm
      ? normDetail(pass, params.embeddingNorm, run.sum.row(position), run.stream[0]!.row(position))
      : null,
    output: f32(run.stream[0]!.row(position)),
    matches: true,
  };
}

const STYLES = { pre: 'pre', parallel: 'parallel', post: 'post', sandwich: 'sandwich' } as const;

function layerDetail(pass: SmallPass, layer: number, position: number): LayerDetail {
  const { shape, params, run } = pass;
  const record = run.layers[layer]!;
  const t = position;
  const base = {
    layer,
    position: t,
    style: STYLES[shape.style],
    dtype: 'float64',
    hidden: shape.hidden,
    input: f32(record.input.row(t)),
    output: f32(record.output.row(t)),
  };
  if (record.skipped) {
    return {
      ...base,
      skipped: true,
      norms: {},
      attention: null,
      mlp: null,
      mid: null,
      matches: true,
    };
  }
  const p: LayerParams = params.layers[layer]!;
  const norms: Partial<Record<NormRole, NormDetail>> = {};
  for (const [role, seen] of Object.entries(record.norms)) {
    norms[role as NormRole] = normDetail(
      pass,
      p.norms[role as NormRole]!,
      seen.input.row(t),
      seen.output.row(t),
    );
  }
  const n = run.stream[0]!.rows;
  const keys = shape.causal ? t + 1 : n;
  const { heads, kvHeads, headDim } = shape;
  const group = heads / kvHeads;
  const qDot = record.qDot.row(t);
  const scores = Array.from({ length: heads }, (_, h) => {
    const g = Math.floor(h / group);
    return Float32Array.from({ length: keys }, (_, j) => {
      const k = record.kDot.row(j);
      let total = 0;
      for (let d = 0; d < headDim; d += 1) total += qDot[h * headDim + d]! * k[g * headDim + d]!;
      return total * shape.scale;
    });
  });
  const probs = Array.from({ length: heads }, (_, h) =>
    Float32Array.from({ length: keys }, (_, j) => record.probs[(h * n + t) * n + j]!),
  );
  let qkNorm: AttentionDetail['qkNorm'] = null;
  if (record.qNormed && record.kNormed && p.qNorm && p.kNorm) {
    const perHead = shape.qkNorm === 'head';
    qkNorm = {
      kind: perHead ? 'head' : 'full',
      q: normDetail(
        pass,
        { weight: p.qNorm, bias: null },
        record.q.row(t),
        record.qNormed.row(t),
        'rms',
        perHead ? heads : 1,
      ),
      k: normDetail(
        pass,
        { weight: p.kNorm, bias: null },
        record.k.data.subarray(0, keys * record.k.cols),
        record.kNormed.data.subarray(0, keys * record.kNormed.cols),
        'rms',
        perHead ? keys * kvHeads : keys,
      ),
    };
  }
  let rotary: AttentionDetail['rotary'] = null;
  if (shape.positions === 'rotary') {
    const { cos, sin } = rotaryAngles(shape, n);
    const dims = shape.rotaryDims;
    const cut = (values: Float64Array) =>
      Array.from({ length: keys }, (_, j) => f32(values.subarray(j * dims, (j + 1) * dims)));
    rotary = { dims, cos: cut(cos), sin: cut(sin), matches: true };
  }
  const split = (values: Float32Array, width: number) =>
    Array.from({ length: keys }, (_, j) => values.subarray(j * width, (j + 1) * width));
  const attention: AttentionDetail = {
    heads,
    kvHeads,
    headDim,
    keys,
    inputs: split(rows(record.attentionIn, keys), shape.hidden),
    q: f32(record.q.row(t)),
    k: split(rows(record.k, keys), record.k.cols),
    v: split(rows(record.v, keys), record.v.cols),
    bias: { q: shape.bias.qkv, k: shape.bias.qkv, v: shape.bias.qkv, o: shape.bias.o },
    qkNorm,
    rotary,
    qDot: f32(qDot),
    kDot: split(rows(record.kDot, keys), record.kDot.cols),
    scale: shape.scale,
    scores,
    probs,
    mixed: f32(record.mixed.row(t)),
    output: f32(record.attentionOut.row(t)),
    silenced: record.silenced,
    matches: true,
  };
  const mlp: MlpDetail = {
    gated: shape.gated,
    activation: shape.activation,
    input: f32(record.mlpIn.row(t)),
    gate: record.gate ? f32(record.gate.row(t)) : null,
    up: f32(record.up.row(t)),
    act: f32(record.act.row(t)),
    product: record.product ? f32(record.product.row(t)) : null,
    output: f32(record.mlpOut.row(t)),
    bias: { gate: shape.gated && shape.bias.mlp, up: shape.bias.mlp, down: shape.bias.mlp },
    matches: true,
  };
  return {
    ...base,
    skipped: false,
    norms,
    attention,
    mlp,
    mid: record.mid ? f32(record.mid.row(t)) : null,
    matches: true,
  };
}

function outputDetail(pass: SmallPass): OutputDetail {
  const { run, params, shape } = pass;
  const last = run.stream[run.stream.length - 1]!;
  const t = last.rows - 1;
  const logits = run.logits.row(t);
  const order = Array.from(logits.keys())
    .filter((id) => id !== pass.text.mask)
    .sort((a, b) => logits[b]! - logits[a]!)
    .slice(0, NEXT);
  const vector = (run.narrowed ?? run.normed ?? last).row(t);
  return {
    position: t,
    input: f32(last.row(t)),
    norm:
      params.finalNorm && run.normed
        ? normDetail(pass, params.finalNorm, last.row(t), run.normed.row(t))
        : null,
    projected: run.narrowed ? f32(run.narrowed.row(t)) : null,
    vector: f32(vector),
    vocab: shape.vocab,
    ids: order,
    logits: order.map((id) => logits[id]!),
    logTotal: logSumExp(logits),
    bias: false,
    matches: true,
  };
}

function weightSlice(
  pass: SmallPass,
  need: Extract<Need, { kind: 'weights' }>,
): WeightSlice | null {
  const { params } = pass;
  let weight: Tensor | null = null;
  let bias: Tensor | null = null;
  if (need.layer >= 0) {
    const p = params.layers[need.layer];
    if (!p) return null;
    const pick: Record<string, [Tensor | null, Tensor | null]> = {
      q: [p.q, p.qBias],
      k: [p.k, p.kBias],
      v: [p.v, p.vBias],
      o: [p.o, p.oBias],
      gate: [p.gate, p.gateBias],
      up: [p.up, p.upBias],
      down: [p.down, p.downBias],
    };
    [weight, bias] = pick[need.matrix] ?? [null, null];
  } else {
    weight =
      {
        embed: params.embed,
        position: params.position,
        unembed: params.unembed,
        projectIn: params.projectIn,
        projectOut: params.projectOut,
      }[need.matrix as 'embed'] ?? null;
  }
  if (!weight) return null;
  if (need.axis === 'row') {
    if (need.index >= weight.rows) return null;
    return {
      values: f32(weight.row(need.index)),
      bias: bias ? bias.data[need.index]! : null,
    };
  }
  if (need.index >= weight.cols) return null;
  return {
    values: Float32Array.from(
      { length: weight.rows },
      (_, r) => weight.data[r * weight.cols + need.index]!,
    ),
    bias: null,
  };
}

/** One record a calculation reads, as the engine would give it for the full model. */
export function smallDetail(pass: SmallPass, need: Need): unknown {
  switch (need.kind) {
    case 'embedding':
      return embeddingDetail(pass, need.position);
    case 'layer':
      return need.layer < pass.shape.layers ? layerDetail(pass, need.layer, need.position) : null;
    case 'output':
      return pass.shape.causal ? outputDetail(pass) : null;
    case 'weights':
      return weightSlice(pass, need);
  }
}

/** Everything a calculation needs, read from the small model. */
export function smallLoaded(pass: SmallPass, needs: Need[]): Loaded {
  const loaded: Loaded = new Map();
  for (const need of needs) {
    const value = smallDetail(pass, need);
    if (value !== null) loaded.set(needKey(pass.trace, need), value);
  }
  return loaded;
}
