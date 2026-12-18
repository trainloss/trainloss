import type { ModelInfo } from '@shared/models';
import { decodeFloat32 } from '../../lib/binary';
import { callEngine } from '../../state/engine';
import { engineSource } from './weights';

/** The engine traces at most this many tokens of the text. */
export const MAX_TRACE_TOKENS = 128;

export type HeadMetric = 'spread' | 'previous' | 'first';

export const HEAD_METRICS: { id: HeadMetric; label: string; scale: string }[] = [
  { id: 'spread', label: 'Spread', scale: 'Attention spread' },
  { id: 'previous', label: 'Previous token', scale: 'Attention to the previous token' },
  { id: 'first', label: 'First token', scale: 'Attention to the first token' },
];

export interface Prediction {
  id: number;
  prob: number;
}

export interface InferenceTrace {
  id: number;
  device: string;
  /** The torch dtype the model ran in, such as bfloat16. */
  dtype: string;
  tokens: { id: number; text: string }[];
  truncated: boolean;
  layerCount: number;
  headCount: number;
  /** Residual stream norm by state (input, then after each layer) and position. */
  residualNorms: Float32Array;
  /** How far each layer moved the residual stream, by layer and position. */
  updateNorms: Float32Array;
  heads: Record<HeadMetric, Float32Array>;
  /**
   * Top-1 token and probability by state and position, and the top few at the last
   * position for each state; null for encoder models.
   */
  lens: { ids: number[]; probs: Float32Array; last: Prediction[][] } | null;
  next: Prediction[] | null;
  texts: Map<number, string>;
  elapsedMs: number;
  /** True when the trace ran an edited architecture with fresh weights. */
  untrained: boolean;
}

interface RawTrace {
  id: number;
  device: string;
  dtype: string;
  tokens: { id: number; text: string }[];
  truncated: boolean;
  layerCount: number;
  headCount: number;
  residualNorms: string;
  updateNorms: string;
  heads: Record<HeadMetric, string>;
  lens: { ids: number[]; probs: string; last?: Prediction[][] } | null;
  next: Prediction[] | null;
  texts: Record<string, string>;
  elapsedMs: number;
  untrained?: boolean;
}

export function decodeTrace(raw: RawTrace): InferenceTrace {
  return {
    ...raw,
    residualNorms: decodeFloat32(raw.residualNorms),
    updateNorms: decodeFloat32(raw.updateNorms),
    heads: {
      spread: decodeFloat32(raw.heads.spread),
      previous: decodeFloat32(raw.heads.previous),
      first: decodeFloat32(raw.heads.first),
    },
    lens: raw.lens
      ? { ids: raw.lens.ids, probs: decodeFloat32(raw.lens.probs), last: raw.lens.last ?? [] }
      : null,
    texts: new Map(Object.entries(raw.texts).map(([id, text]) => [Number(id), text])),
    untrained: raw.untrained ?? false,
  };
}

/** Layers to skip and heads to switch off, by layer index from 0. */
export interface TraceAblations {
  skip: number[];
  heads: Record<string, number[]>;
}

export interface TraceOptions {
  ablate?: TraceAblations | null;
  /** Configuration values that differ from the checkpoint's; the model is then untrained. */
  config?: Record<string, unknown> | null;
}

export async function runTrace(
  info: ModelInfo,
  text: string,
  options: TraceOptions = {},
): Promise<InferenceTrace> {
  const source = engineSource(info);
  if (!source) throw new Error('This model has no weights to run');
  const ablate =
    options.ablate && (options.ablate.skip.length || Object.keys(options.ablate.heads).length)
      ? options.ablate
      : null;
  const config = options.config && Object.keys(options.config).length ? options.config : null;
  return decodeTrace(
    await callEngine<RawTrace>('inference.trace', {
      source,
      text,
      ...(ablate ? { ablate } : {}),
      ...(config ? { config } : {}),
    }),
  );
}

/** One head's attention from the latest trace, as rows of queries over keys. */
export async function loadAttention(
  trace: InferenceTrace,
  layer: number,
  head: number,
): Promise<Float32Array> {
  const result = await callEngine<{ size: number; data: string }>('inference.attention', {
    trace: trace.id,
    layer,
    head,
  });
  return decodeFloat32(result.data);
}

export interface LensRow {
  /** 0 is the input to the first layer; n is the output of layer n - 1. */
  state: number;
  id: number | null;
  text: string | null;
  prob: number | null;
  norm: number;
}

/** What each layer would predict at one position, with the residual norm there. */
export function lensAt(trace: InferenceTrace, position: number): LensRow[] {
  const count = trace.tokens.length;
  return Array.from({ length: trace.layerCount + 1 }, (_, state) => {
    const index = state * count + position;
    const id = trace.lens ? (trace.lens.ids[index] ?? null) : null;
    return {
      state,
      id,
      text: id === null ? null : (trace.texts.get(id) ?? null),
      prob: trace.lens ? (trace.lens.probs[index] ?? null) : null,
      norm: trace.residualNorms[index] ?? 0,
    };
  });
}

/** Query head values by layer, for coloring the 3D view. */
export function headLevels(trace: InferenceTrace, metric: HeadMetric): Map<number, Float32Array> {
  const values = trace.heads[metric];
  const levels = new Map<number, Float32Array>();
  for (let layer = 0; layer < trace.layerCount; layer += 1) {
    levels.set(layer, values.subarray(layer * trace.headCount, (layer + 1) * trace.headCount));
  }
  return levels;
}

/** How far each layer moved the stream at one position, scaled so the largest is 1. */
export function layerLevels(trace: InferenceTrace, position: number): Float32Array {
  const count = trace.tokens.length;
  const levels = new Float32Array(trace.layerCount);
  let max = 0;
  for (let layer = 0; layer < trace.layerCount; layer += 1) {
    const value = trace.updateNorms[layer * count + position] ?? 0;
    levels[layer] = value;
    max = Math.max(max, value);
  }
  if (max > 0) for (let layer = 0; layer < levels.length; layer += 1) levels[layer]! /= max;
  return levels;
}

/**
 * Notes for the 3D view: the lens prediction after each layer where it differs from the
 * one before, and always the last one.
 */
export function lensNotes(
  rows: LensRow[],
  format: (text: string) => string,
): (string | null)[] | null {
  if (!rows.some((row) => row.text !== null)) return null;
  return rows.map((row, index) => {
    if (row.text === null) return null;
    const last = index === rows.length - 1;
    if (!last && index > 0 && rows[index - 1]?.id === row.id) return null;
    return format(row.text);
  });
}

/** A round axis maximum at or above `value`: 1, 2 or 5 times a power of ten. */
export function niceMax(value: number): number {
  if (value <= 0) return 1;
  const power = 10 ** Math.floor(Math.log10(value));
  const step = [1, 2, 5, 10].find((candidate) => candidate * power >= value) ?? 10;
  return step * power;
}

export function percent(value: number): string {
  if (value >= 0.995) return '100%';
  if (value < 0.001) return '<0.1%';
  return `${(value * 100).toFixed(value < 0.1 ? 1 : 0)}%`;
}
