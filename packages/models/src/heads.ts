import type { ArchitectureSpec } from './spec';
import { classifyTensor, storesInputFirst, type TensorEntry, type TensorRoleName } from './tensors';

/**
 * Which tensors to read for one layer's weight view, and along which axis their units
 * lie. Attention units are head dimensions; MLP units are hidden neurons.
 */
export interface UnitRequest {
  name: string;
  role: TensorRoleName;
  /** 0 when units are rows, 1 when they are columns. */
  axis: 0 | 1;
}

interface Entry extends TensorEntry {
  file?: string;
}

const PROJECTIONS: TensorRoleName[] = ['q', 'k', 'v', 'qkv', 'o', 'up', 'gate', 'up_gate'];

/**
 * PyTorch linear layers store [out, in]; GPT-2's Conv1D stores [in, out]. Output-side
 * projections are read by output unit, the output projections by input unit.
 */
export function unitRequests(
  spec: ArchitectureSpec,
  tensors: readonly Entry[],
  layer: number,
): UnitRequest[] {
  const requests: UnitRequest[] = [];
  for (const tensor of tensors) {
    const role = classifyTensor(tensor.name, spec);
    if (role.layer !== layer || role.isBias || tensor.shape.length !== 2) continue;
    if (!PROJECTIONS.includes(role.role)) continue;
    const inputFirst = storesInputFirst(spec, role);
    const byInput = role.role === 'o';
    const axis: 0 | 1 = byInput !== inputFirst ? 1 : 0;
    requests.push({ name: tensor.name, role: role.role, axis });
  }
  return requests;
}

function sumSquares(units: Float32Array, start: number, length: number): number {
  let total = 0;
  for (let i = start; i < start + length; i += 1) total += (units[i] ?? 0) ** 2;
  return total;
}

export interface HeadSquares {
  /** Squared weight norm per query head: query plus output projection. */
  query: Float64Array;
  /** Squared weight norm per key/value head: key plus value projection. */
  kv: Float64Array;
}

/**
 * Folds per-unit norms into squared norms per head. GPT-2 keeps query, key and value
 * side by side; GPT-NeoX interleaves them per head.
 */
export function headSquares(
  spec: ArchitectureSpec,
  units: readonly { role: TensorRoleName; norms: Float32Array }[],
): HeadSquares {
  const { heads, kvHeads, headDim: d } = spec;
  const query = new Float64Array(heads);
  const kv = new Float64Array(kvHeads);
  for (const { role, norms } of units) {
    if (role === 'q' || role === 'o') {
      for (let head = 0; head < heads; head += 1) query[head]! += sumSquares(norms, head * d, d);
    } else if (role === 'k' || role === 'v') {
      for (let head = 0; head < kvHeads; head += 1) kv[head]! += sumSquares(norms, head * d, d);
    } else if (role === 'qkv') {
      const interleaved = spec.modelType === 'gpt_neox';
      for (let head = 0; head < heads; head += 1) {
        const q = interleaved ? head * 3 * d : head * d;
        query[head]! += sumSquares(norms, q, d);
      }
      for (let head = 0; head < kvHeads; head += 1) {
        const k = interleaved ? head * 3 * d + d : heads * d + head * d;
        const v = interleaved ? head * 3 * d + 2 * d : heads * d + kvHeads * d + head * d;
        kv[head]! += sumSquares(norms, k, d) + sumSquares(norms, v, d);
      }
    }
  }
  return { query, kv };
}

/** Combines up and gate norms into one squared norm per MLP unit. */
export function mlpSquares(
  spec: ArchitectureSpec,
  units: readonly { role: TensorRoleName; norms: Float32Array }[],
): Float64Array {
  const size = spec.intermediateSize;
  const squares = new Float64Array(size);
  for (const { role, norms } of units) {
    if (role === 'up' || role === 'gate') {
      for (let i = 0; i < size; i += 1) squares[i]! += (norms[i] ?? 0) ** 2;
    } else if (role === 'up_gate') {
      // Fused [gate; up] projections stack the two halves.
      for (let i = 0; i < size; i += 1) {
        squares[i]! += (norms[i] ?? 0) ** 2 + (norms[size + i] ?? 0) ** 2;
      }
    }
  }
  return squares;
}

/** Root mean square of consecutive buckets, to match a smaller number of drawn points. */
export function bucketRms(squares: Float64Array, buckets: number): Float32Array {
  const result = new Float32Array(buckets);
  for (let bucket = 0; bucket < buckets; bucket += 1) {
    const start = Math.floor((bucket * squares.length) / buckets);
    const end = Math.max(start + 1, Math.floor(((bucket + 1) * squares.length) / buckets));
    let total = 0;
    for (let i = start; i < end; i += 1) total += squares[i] ?? 0;
    result[bucket] = Math.sqrt(total / (end - start));
  }
  return result;
}
