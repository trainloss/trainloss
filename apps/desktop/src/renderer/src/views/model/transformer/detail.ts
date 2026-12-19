import { useEffect, useState } from 'react';
import { decodeFloat32 } from '../../../lib/binary';
import { errorMessage } from '../../../lib/bridge';
import { callEngine } from '../../../state/engine';
import type { InferenceTrace } from '../inference';

/**
 * Every number one part of a transformer works with for one token, read from the engine
 * when a pass is looked at closely. The engine runs the traced text again with the part
 * recorded and checks that the numbers add up.
 */

export interface NormDetail {
  kind: 'rms' | 'layer';
  input: Float32Array;
  output: Float32Array;
  weight: Float32Array | null;
  bias: Float32Array | null;
  eps: number;
  matches: boolean;
  /** For a norm applied to several vectors at once: how many, one per row. */
  rows?: number;
}

export type Matrix = 'q' | 'k' | 'v' | 'o' | 'gate' | 'up' | 'down';
export type ModelMatrix = 'embed' | 'position' | 'unembed' | 'projectIn' | 'projectOut';

export interface AttentionDetail {
  heads: number;
  kvHeads: number;
  headDim: number;
  /** Tokens the query reads: up to and including its own, or all of them. */
  keys: number;
  /** What the projections read, one vector per key position. */
  inputs: Float32Array[];
  q: Float32Array;
  k: Float32Array[];
  v: Float32Array[];
  bias: { q: boolean; k: boolean; v: boolean; o: boolean };
  qkNorm: { kind: 'head' | 'full'; q: NormDetail; k: NormDetail } | null;
  rotary: { dims: number; cos: Float32Array[]; sin: Float32Array[]; matches: boolean } | null;
  /** The query and keys as they are dotted: after any norm and turn. */
  qDot: Float32Array;
  kDot: Float32Array[];
  scale: number;
  /** Per head, one score and one share per key. */
  scores: Float32Array[];
  probs: Float32Array[];
  /** The heads' outputs side by side: what the output projection reads. */
  mixed: Float32Array;
  output: Float32Array;
  silenced: number[];
  matches: boolean;
}

export interface MlpDetail {
  gated: boolean;
  activation: 'silu' | 'gelu' | 'gelu_tanh' | 'relu' | 'quick_gelu' | 'other';
  input: Float32Array;
  gate: Float32Array | null;
  up: Float32Array;
  act: Float32Array;
  product: Float32Array | null;
  output: Float32Array;
  bias: { gate: boolean; up: boolean; down: boolean };
  matches: boolean;
}

export type NormRole = 'attention' | 'mlp' | 'attentionOut' | 'mlpOut';

export interface LayerDetail {
  layer: number;
  position: number;
  style: 'pre' | 'parallel' | 'post' | 'sandwich';
  dtype: string;
  hidden: number;
  input: Float32Array;
  output: Float32Array;
  skipped: boolean;
  norms: Partial<Record<NormRole, NormDetail>>;
  attention: AttentionDetail | null;
  mlp: MlpDetail | null;
  /** The stream between attention and the MLP, where the block has one. */
  mid: Float32Array | null;
  matches: boolean;
}

export interface EmbeddingDetail {
  position: number;
  id: number;
  parts: { name: 'token' | 'position' | 'segment'; index: number; row: Float32Array }[];
  projected: Float32Array | null;
  sum: Float32Array;
  norm: NormDetail | null;
  output: Float32Array;
  matches: boolean;
}

export interface OutputDetail {
  position: number;
  input: Float32Array;
  norm: NormDetail | null;
  projected: Float32Array | null;
  /** What the output layer reads: the normed (and projected) vector. */
  vector: Float32Array;
  vocab: number;
  ids: number[];
  logits: number[];
  logTotal: number;
  bias: boolean;
  matches: boolean;
}

export interface WeightSlice {
  values: Float32Array;
  bias: number | null;
}

type Raw = Record<string, unknown>;

function floats(value: unknown): Float32Array {
  return decodeFloat32(value as string);
}

function maybe(value: unknown): Float32Array | null {
  return typeof value === 'string' ? decodeFloat32(value) : null;
}

/** Splits a flat array into `count` rows of equal length. */
export function rows(values: Float32Array, count: number): Float32Array[] {
  const width = count ? values.length / count : 0;
  return Array.from({ length: count }, (_, row) => values.subarray(row * width, (row + 1) * width));
}

function norm(raw: unknown): NormDetail | null {
  if (!raw) return null;
  const value = raw as Raw;
  return {
    kind: value['kind'] as 'rms' | 'layer',
    input: floats(value['input']),
    output: floats(value['output']),
    weight: maybe(value['weight']),
    bias: maybe(value['bias']),
    eps: value['eps'] as number,
    matches: Boolean(value['matches']),
    rows: (value['rows'] as number | undefined) ?? undefined,
  };
}

export function decodeLayer(raw: Raw): LayerDetail {
  const attention = raw['attention'] as Raw | undefined;
  const mlp = raw['mlp'] as Raw | undefined;
  const norms: Partial<Record<NormRole, NormDetail>> = {};
  for (const [role, value] of Object.entries((raw['norms'] as Raw | undefined) ?? {})) {
    const decoded = norm(value);
    if (decoded) norms[role as NormRole] = decoded;
  }
  let decodedAttention: AttentionDetail | null = null;
  if (attention) {
    const keys = attention['keys'] as number;
    const heads = attention['heads'] as number;
    const rotary = attention['rotary'] as Raw | null;
    const qkNorm = attention['qkNorm'] as Raw | null;
    decodedAttention = {
      heads,
      kvHeads: attention['kvHeads'] as number,
      headDim: attention['headDim'] as number,
      keys,
      inputs: rows(floats(attention['inputs']), keys),
      q: floats(attention['q']),
      k: rows(floats(attention['k']), keys),
      v: rows(floats(attention['v']), keys),
      bias: attention['bias'] as AttentionDetail['bias'],
      qkNorm: qkNorm
        ? {
            kind: qkNorm['kind'] as 'head' | 'full',
            q: norm(qkNorm['q'])!,
            k: norm(qkNorm['k'])!,
          }
        : null,
      rotary: rotary
        ? {
            dims: rotary['dims'] as number,
            cos: rows(floats(rotary['cos']), keys),
            sin: rows(floats(rotary['sin']), keys),
            matches: Boolean(rotary['matches']),
          }
        : null,
      qDot: floats(attention['qDot']),
      kDot: rows(floats(attention['kDot']), keys),
      scale: attention['scale'] as number,
      scores: rows(floats(attention['scores']), heads),
      probs: rows(floats(attention['probs']), heads),
      mixed: floats(attention['mixed']),
      output: floats(attention['output']),
      silenced: (attention['silenced'] as number[] | undefined) ?? [],
      matches: Boolean(attention['matches']),
    };
  }
  return {
    layer: raw['layer'] as number,
    position: raw['position'] as number,
    style: raw['style'] as LayerDetail['style'],
    dtype: raw['dtype'] as string,
    hidden: raw['hidden'] as number,
    input: floats(raw['input']),
    output: floats(raw['output']),
    skipped: Boolean(raw['skipped']),
    norms,
    attention: decodedAttention,
    mlp: mlp
      ? {
          gated: Boolean(mlp['gated']),
          activation: mlp['activation'] as MlpDetail['activation'],
          input: floats(mlp['input']),
          gate: maybe(mlp['gate']),
          up: floats(mlp['up']),
          act: floats(mlp['act']),
          product: maybe(mlp['product']),
          output: floats(mlp['output']),
          bias: mlp['bias'] as MlpDetail['bias'],
          matches: Boolean(mlp['matches']),
        }
      : null,
    mid: maybe(raw['mid']),
    matches: Boolean(raw['matches']),
  };
}

export function decodeEmbedding(raw: Raw): EmbeddingDetail {
  return {
    position: raw['position'] as number,
    id: raw['id'] as number,
    parts: (raw['parts'] as Raw[]).map((part) => ({
      name: part['name'] as 'token' | 'position' | 'segment',
      index: part['index'] as number,
      row: floats(part['row']),
    })),
    projected: maybe(raw['projected']),
    sum: floats(raw['sum']),
    norm: norm(raw['norm']),
    output: floats(raw['output']),
    matches: Boolean(raw['matches']),
  };
}

export function decodeOutput(raw: Raw): OutputDetail {
  return {
    position: raw['position'] as number,
    input: floats(raw['input']),
    norm: norm(raw['norm']),
    projected: maybe(raw['projected']),
    vector: floats(raw['vector']),
    vocab: raw['vocab'] as number,
    ids: raw['ids'] as number[],
    logits: raw['logits'] as number[],
    logTotal: raw['logTotal'] as number,
    bias: Boolean(raw['bias']),
    matches: Boolean(raw['matches']),
  };
}

/** What a view needs from the engine before it can write its numbers out. */
export type Need =
  | { kind: 'layer'; layer: number; position: number }
  | { kind: 'embedding'; position: number }
  | { kind: 'output' }
  | {
      kind: 'weights';
      layer: number;
      matrix: Matrix | ModelMatrix;
      index: number;
      axis: 'row' | 'column';
    };

export function needKey(trace: InferenceTrace, need: Need): string {
  return `${trace.id}:${JSON.stringify(need)}`;
}

const pending = new Map<string, Promise<unknown>>();
const MAX_PENDING = 200;

/** Reads one thing from the engine, once per trace. */
export function load(trace: InferenceTrace, need: Need): Promise<unknown> {
  const key = needKey(trace, need);
  let entry = pending.get(key);
  if (!entry) {
    if (pending.size > MAX_PENDING) pending.clear();
    entry = request(trace, need);
    pending.set(key, entry);
    entry.catch(() => pending.delete(key));
  }
  return entry;
}

async function request(trace: InferenceTrace, need: Need): Promise<unknown> {
  switch (need.kind) {
    case 'layer':
      return decodeLayer(
        await callEngine<Raw>('inference.layer', {
          trace: trace.id,
          layer: need.layer,
          position: need.position,
        }),
      );
    case 'embedding':
      return decodeEmbedding(
        await callEngine<Raw>('inference.embedding', { trace: trace.id, position: need.position }),
      );
    case 'output':
      return decodeOutput(await callEngine<Raw>('inference.output', { trace: trace.id }));
    case 'weights': {
      const result = await callEngine<{ values: string; bias: number | null }>(
        'inference.weights',
        {
          trace: trace.id,
          layer: need.layer,
          matrix: need.matrix,
          index: need.index,
          axis: need.axis,
        },
      );
      return { values: decodeFloat32(result.values), bias: result.bias } satisfies WeightSlice;
    }
  }
}

/** What has been read for a view, by `needKey`. */
export type Loaded = Map<string, unknown>;

/** Reads everything a view needs; the map fills in as the answers come. */
export function useNeeds(
  trace: InferenceTrace | null,
  needs: Need[],
): { loaded: Loaded; error: string | null; busy: boolean } {
  const key = trace ? needs.map((need) => needKey(trace, need)).join('|') : '';
  const [state, setState] = useState<{ key: string; loaded: Loaded; error: string | null }>({
    key: '',
    loaded: new Map(),
    error: null,
  });
  useEffect(() => {
    if (!trace || !needs.length) return;
    let cancelled = false;
    Promise.all(
      needs.map((need) =>
        load(trace, need).then((value) => [needKey(trace, need), value] as const),
      ),
    )
      .then((entries) => {
        if (!cancelled) setState({ key, loaded: new Map(entries), error: null });
      })
      .catch((error: unknown) => {
        if (!cancelled) setState({ key, loaded: new Map(), error: errorMessage(error) });
      });
    return () => {
      cancelled = true;
    };
    // The key stands for the trace and the needs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  const current = state.key === key;
  return {
    loaded: current ? state.loaded : new Map(),
    error: current ? state.error : null,
    busy: Boolean(trace && needs.length && !current),
  };
}
