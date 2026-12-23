import {
  bucketRms,
  headSquares,
  mlpSquares,
  unitRequests,
  type ArchitectureSpec,
} from '@trainloss/models';
import { parseModelSource, type ModelInfo, type ModelTensor } from '@shared/models';
import { decodeFloat32 } from '../../lib/binary';
import { callEngine } from '../../state/engine';

export type EngineSource =
  { kind: 'local'; path: string } | { kind: 'hub'; repo: string; revision: string };

export function engineSource(info: ModelInfo): EngineSource | null {
  if (info.path) return { kind: 'local', path: info.path };
  const parsed = parseModelSource(info.source);
  if (parsed.kind !== 'hub') return null;
  return { kind: 'hub', repo: parsed.repo, revision: info.revision ?? parsed.revision };
}

/** Where weights are read: from disk when the files are there, from the Hub otherwise. */
function weightSource(info: ModelInfo): EngineSource | null {
  return info.cached ? { kind: 'local', path: info.cached } : engineSource(info);
}

/** Whether the weights are on disk, so reading every layer downloads nothing. */
export function weightsOnDisk(info: ModelInfo): boolean {
  return Boolean(info.path ?? info.cached);
}

/** The repository to download before the model can run, or null when it is on disk. */
export function missingModel(info: ModelInfo): string | null {
  if (weightsOnDisk(info)) return null;
  const source = parseModelSource(info.source);
  // Downloads are of what is published now. The engine fetches another revision itself.
  return source.kind === 'hub' && source.revision === 'main' ? source.repo : null;
}

export interface LayerWeights {
  query: Float64Array;
  kv: Float64Array;
  neurons: Float32Array;
}

/** Reads unit norms for one layer and folds them into per-head and per-point values. */
export async function loadLayerWeights(
  spec: ArchitectureSpec,
  info: ModelInfo,
  layer: number,
  points: number,
): Promise<LayerWeights> {
  const source = weightSource(info);
  if (!source) throw new Error('This model has no weight files to read');
  const files = new Map(info.tensors.map((tensor) => [tensor.name, tensor.file]));
  const requests = unitRequests(spec, info.tensors, layer);
  const units = await Promise.all(
    requests.map(async (request) => {
      const result = await callEngine<{ count: number; data: string }>('weights.unitNorms', {
        source,
        file: files.get(request.name),
        name: request.name,
        axis: request.axis,
      });
      return { role: request.role, norms: decodeFloat32(result.data) };
    }),
  );
  const { query, kv } = headSquares(spec, units);
  return { query, kv, neurons: bucketRms(mlpSquares(spec, units), points) };
}

export interface TensorStats {
  name: string;
  dtype: string;
  shape: number[];
  count: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  absMax: number | null;
  l2: number | null;
  zeroFraction: number;
  nonFinite: number;
  histogram: { min: number; max: number; counts: number[] };
}

export async function loadStats(info: ModelInfo, tensors: ModelTensor[]): Promise<TensorStats[]> {
  const source = weightSource(info);
  if (!source) throw new Error('This model has no weight files to read');
  const result = await callEngine<{ tensors: TensorStats[] }>('weights.stats', {
    source,
    tensors: tensors.map((tensor) => ({ file: tensor.file, name: tensor.name })),
  });
  return result.tensors;
}

export interface BlockMatrix {
  shape: number[];
  rows: number;
  cols: number;
  absMax: number;
  rmsMax: number;
  means: Float32Array;
  rms: Float32Array;
}

export async function loadMatrix(
  info: ModelInfo,
  tensor: ModelTensor,
  size = 96,
): Promise<BlockMatrix> {
  const source = weightSource(info);
  if (!source) throw new Error('This model has no weight files to read');
  const result = await callEngine<{
    shape: number[];
    rows: number;
    cols: number;
    absMax: number;
    rmsMax: number;
    data: string;
    rms: string;
  }>('weights.matrix', {
    source,
    file: tensor.file,
    name: tensor.name,
    rows: size,
    cols: size,
  });
  return {
    shape: result.shape,
    rows: result.rows,
    cols: result.cols,
    absMax: result.absMax,
    rmsMax: result.rmsMax,
    means: decodeFloat32(result.data),
    rms: decodeFloat32(result.rms),
  };
}
