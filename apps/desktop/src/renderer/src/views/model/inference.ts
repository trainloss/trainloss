import { TRACE_GONE } from '@shared/engine';
import type { PassCacheKey } from '@shared/ipc';
import type { ModelInfo } from '@shared/models';
import type { LayerNote } from '@trainloss/viz';
import { decodeFloat32 } from '../../lib/binary';
import { invoke } from '../../lib/bridge';
import { bringModel } from '../../state/downloads';
import { callEngine, EngineError } from '../../state/engine';
import { engineSource, missingModel, type EngineSource } from './weights';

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
  /** The score before the softmax, for the final predictions. */
  logit?: number;
}

/** How an edited model's weights came from the checkpoint's. */
export interface Adaptation {
  copied: number;
  reshaped: number;
  fresh: number;
  addedLayers: number;
  notes: string[];
  /** Whether it predicts what the checkpoint does, to within rounding. */
  sameAsCheckpoint: boolean;
}

/** What each layer added to the stream, split between attention and the MLP. */
export interface LayerParts {
  /** By layer and position. */
  attentionNorms: Float32Array;
  mlpNorms: Float32Array;
  /** The first `sampleDims` numbers, by layer, position and dimension. */
  attention: Float32Array;
  mlp: Float32Array;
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
  /** True when the pass was read back from an earlier run instead of running now. */
  cached: boolean;
  /** True when the trace ran an edited architecture with fresh weights. */
  untrained: boolean;
  /** For an edited model: how its weights came from the checkpoint's. */
  adapted: Adaptation | null;
  /** Numbers in each vector of the stream. */
  hiddenSize: number;
  /** How many of each vector's numbers the samples hold. */
  sampleDims: number;
  /** The first numbers of the stream, by state, position and dimension. */
  residualSample: Float32Array | null;
  /** The first numbers of each token's embedding row, by position and dimension. */
  embeddingSample: Float32Array | null;
  /** Null when the blocks normalize after adding, where no split exists. */
  parts: LayerParts | null;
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
  adapted?: Adaptation | null;
  hiddenSize?: number;
  sampleDims?: number;
  residualSample?: string;
  embeddingSample?: string | null;
  parts?: { attentionNorms: string; mlpNorms: string; attention: string; mlp: string } | null;
}

export function decodeTrace(raw: RawTrace, cached = false): InferenceTrace {
  return {
    ...raw,
    cached,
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
    adapted: raw.adapted ?? null,
    hiddenSize: raw.hiddenSize ?? 0,
    sampleDims: raw.sampleDims ?? 0,
    residualSample: raw.residualSample ? decodeFloat32(raw.residualSample) : null,
    embeddingSample: raw.embeddingSample ? decodeFloat32(raw.embeddingSample) : null,
    parts: raw.parts
      ? {
          attentionNorms: decodeFloat32(raw.parts.attentionNorms),
          mlpNorms: decodeFloat32(raw.parts.mlpNorms),
          attention: decodeFloat32(raw.parts.attention),
          mlp: decodeFloat32(raw.parts.mlp),
        }
      : null,
  };
}

/** Layers to skip and heads to switch off, by layer index from 0. */
export interface TraceAblations {
  skip: number[];
  heads: Record<string, number[]>;
}

export interface TraceOptions {
  ablate?: TraceAblations | null;
  /** Configuration values that differ from the checkpoint's; the weights are carried over. */
  config?: Record<string, unknown> | null;
  /** Stops waiting for a model that is being downloaded. */
  signal?: AbortSignal;
}

/**
 * Changing this sets aside every stored pass, for when the engine starts returning
 * different numbers or fields for the same request.
 */
const STORE_VERSION = 1;

/** What a trace ran, so it can be stored, and run again when the engine has lost it. */
interface TraceRequest {
  source: EngineSource;
  text: string;
  ablate: TraceAblations | null;
  config: Record<string, unknown> | null;
  /** A local model's folder or file, whose files belong to the stored pass's key. */
  files: string | null;
}

const requests = new WeakMap<InferenceTrace, TraceRequest>();

function storeKey(request: TraceRequest, part: unknown): PassCacheKey {
  const { source, text, ablate, config, files } = request;
  return {
    key: JSON.stringify({ v: STORE_VERSION, source, text, ablate, config, part }),
    files,
  };
}

async function readStored(key: PassCacheKey): Promise<string | null> {
  try {
    return await invoke('passCache:get', key);
  } catch {
    return null;
  }
}

function store(key: PassCacheKey, value: unknown): void {
  // Storing is a convenience: a pass that cannot be stored still shows.
  void invoke('passCache:put', key, JSON.stringify(value)).catch(() => undefined);
}

function traceParams(request: TraceRequest, id?: number): Record<string, unknown> {
  return {
    source: request.source,
    text: request.text,
    ...(request.ablate ? { ablate: request.ablate } : {}),
    ...(request.config ? { config: request.config } : {}),
    ...(id === undefined ? {} : { id }),
  };
}

function requestFor(info: ModelInfo, text: string, options: TraceOptions): TraceRequest {
  const source = engineSource(info);
  if (!source) throw new Error('This model has no weights to run');
  const ablate =
    options.ablate && (options.ablate.skip.length || Object.keys(options.ablate.heads).length)
      ? options.ablate
      : null;
  const config = options.config && Object.keys(options.config).length ? options.config : null;
  return { source, text, ablate, config, files: info.path };
}

/**
 * Runs a text through a model. A text run before with the same model and settings comes
 * back from the store at once, even after the app restarts. For any other, a model that is
 * not on this computer is downloaded first, until `signal` stops the wait.
 */
export async function runTrace(
  info: ModelInfo,
  text: string,
  { signal, ...options }: TraceOptions = {},
): Promise<InferenceTrace> {
  const request = requestFor(info, text, options);
  const key = storeKey(request, 'trace');
  const stored = await readStored(key);
  if (stored) {
    try {
      const trace = decodeTrace(JSON.parse(stored) as RawTrace, true);
      requests.set(trace, request);
      return trace;
    } catch {
      // A damaged entry runs again and is replaced.
    }
  }
  const missing = missingModel(info);
  if (missing) await bringModel(missing, signal);
  const raw = await callEngine<RawTrace>('inference.trace', traceParams(request));
  store(key, raw);
  const trace = decodeTrace(raw);
  requests.set(trace, request);
  return trace;
}

const warming = new Map<string, Promise<void>>();

/**
 * Starts the engine and loads a model in the background, so the first run of a text does
 * not wait for them. Failures are left for the run itself to report, and so is a model that
 * has to be downloaded first.
 */
export function preloadModel(info: ModelInfo, config: Record<string, unknown> | null): void {
  const source = engineSource(info);
  if (!source || missingModel(info)) return;
  const settings = config && Object.keys(config).length ? config : null;
  const key = JSON.stringify({ source, settings });
  if (warming.has(key)) return;
  if (warming.size > 8) warming.clear();
  const loading = callEngine('inference.load', {
    source,
    ...(settings ? { config: settings } : {}),
  })
    .then(() => undefined)
    .catch(() => {
      warming.delete(key);
    });
  warming.set(key, loading);
}

const restoring = new Map<number, Promise<void>>();

/** Runs a stored trace again under its own id, for an engine that does not hold it. */
function restore(trace: InferenceTrace, request: TraceRequest): Promise<void> {
  let running = restoring.get(trace.id);
  if (!running) {
    running = callEngine('inference.trace', traceParams(request, trace.id))
      .then(() => undefined)
      .finally(() => restoring.delete(trace.id));
    restoring.set(trace.id, running);
  }
  return running;
}

/**
 * Reads a detail of a trace from the engine: the numbers one part worked with. Details
 * are stored with the trace, and a trace the engine no longer holds runs again first.
 */
export async function traceDetail<T>(
  trace: InferenceTrace,
  method: string,
  params: Record<string, unknown>,
): Promise<T> {
  const request = requests.get(trace);
  const key = request ? storeKey(request, { method, params }) : null;
  if (key) {
    const stored = await readStored(key);
    if (stored) {
      try {
        return JSON.parse(stored) as T;
      } catch {
        // Read it again below.
      }
    }
  }
  const call = () => callEngine<T>(method, { trace: trace.id, ...params });
  let value: T;
  try {
    value = await call();
  } catch (error) {
    if (!request || !(error instanceof EngineError) || error.code !== TRACE_GONE) throw error;
    await restore(trace, request);
    value = await call();
  }
  if (key) store(key, value);
  return value;
}

/** One head's attention from the latest trace, as rows of queries over keys. */
export async function loadAttention(
  trace: InferenceTrace,
  layer: number,
  head: number,
): Promise<Float32Array> {
  const result = await traceDetail<{ size: number; data: string }>(trace, 'inference.attention', {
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
 * Notes for the 3D view: the token the model would predict if it stopped at each point,
 * with its probability there, written where the prediction changes and carried on over
 * the layers where it stays the same.
 */
export function lensNotes(rows: LensRow[], format: (text: string) => string): LayerNote[] | null {
  if (!rows.some((row) => row.text !== null)) return null;
  const notes: LayerNote[] = [];
  // The token of the last note while it is still being carried on.
  let holding: number | null = null;
  for (const row of rows) {
    const last = notes[notes.length - 1];
    if (row.text === null || row.id === null) {
      holding = null;
    } else if (last && holding === row.id) {
      last.to = row.state;
    } else {
      const chance = row.prob === null ? '' : ` ${percent(row.prob)}`;
      notes.push({ from: row.state, to: row.state, text: `${format(row.text)}${chance}` });
      holding = row.id;
    }
  }
  return notes;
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
