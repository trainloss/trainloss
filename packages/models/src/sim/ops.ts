import { LOCAL_RESPONSE, type Activation } from '../network';

/**
 * The operations a forward pass needs, on plain Float32Arrays in PyTorch's layouts:
 * feature maps are [channels, height, width] and sequences are [positions, width].
 */

export interface Tensor {
  shape: number[];
  data: Float32Array;
}

export const SCALED_TANH = { a: 1.7159, s: 2 / 3 } as const;

export function sizeOf(shape: readonly number[]): number {
  return shape.reduce((total, size) => total * size, 1);
}

export function tensor(shape: number[], data?: Float32Array): Tensor {
  return { shape, data: data ?? new Float32Array(sizeOf(shape)) };
}

/** Applies an activation in place. Softmax runs over the last axis. */
export function activate(values: Tensor, activation: Activation | undefined): void {
  const data = values.data;
  switch (activation) {
    case undefined:
    case 'linear':
    case 'rbf':
      return;
    case 'relu':
      for (let i = 0; i < data.length; i += 1) if (data[i]! < 0) data[i] = 0;
      return;
    case 'sigmoid':
      for (let i = 0; i < data.length; i += 1) data[i] = 1 / (1 + Math.exp(-data[i]!));
      return;
    case 'tanh':
      for (let i = 0; i < data.length; i += 1) data[i] = Math.tanh(data[i]!);
      return;
    case 'scaled-tanh':
      for (let i = 0; i < data.length; i += 1) {
        data[i] = SCALED_TANH.a * Math.tanh(SCALED_TANH.s * data[i]!);
      }
      return;
    case 'gelu':
      for (let i = 0; i < data.length; i += 1) data[i] = gelu(data[i]!);
      return;
    case 'threshold':
      for (let i = 0; i < data.length; i += 1) data[i] = data[i]! > 0 ? 1 : 0;
      return;
    case 'softmax': {
      const width = values.shape[values.shape.length - 1]!;
      for (let start = 0; start < data.length; start += width) {
        softmaxInPlace(data.subarray(start, start + width));
      }
      return;
    }
  }
}

/** GELU as PyTorch computes it by default, with the error function. */
export function gelu(x: number): number {
  return 0.5 * x * (1 + erf(x / Math.SQRT2));
}

/** Abramowitz and Stegun 7.1.26, accurate to about 1.5e-7. */
export function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-a * a);
  return sign * y;
}

export function softmaxInPlace(values: Float32Array): void {
  let max = -Infinity;
  for (const value of values) if (value > max) max = value;
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) {
    const value = Math.exp(values[i]! - max);
    values[i] = value;
    sum += value;
  }
  for (let i = 0; i < values.length; i += 1) values[i]! /= sum;
}

/** First and last output columns whose window index stays inside the input. */
function validRange(size: number, out: number, offset: number, stride: number, padding: number) {
  const start = Math.max(0, Math.ceil((padding - offset) / stride));
  const end = Math.min(out - 1, Math.floor((size - 1 + padding - offset) / stride));
  return [start, end] as const;
}

export interface ConvolutionArgs {
  input: Tensor;
  /** Input maps each filter reads. */
  maps: readonly (readonly number[])[];
  kernel: number;
  stride: number;
  padding: number;
  outHeight: number;
  outWidth: number;
  /** Kernels of one filter: maps × kernel × kernel values. */
  weights(filter: number): Float32Array;
  /** One bias per filter, one per output unit, or none. */
  bias: { kind: 'map' | 'unit'; values: Float32Array } | null;
}

/** A convolution over feature maps, each filter reading its own list of input maps. */
export function convolve(args: ConvolutionArgs): Tensor {
  const { input, maps, kernel, stride, padding, outHeight, outWidth } = args;
  const [, height, width] = input.shape as [number, number, number];
  const plane = outHeight * outWidth;
  const output = tensor([maps.length, outHeight, outWidth]);
  const columns = Array.from({ length: kernel }, (_, kx) =>
    validRange(width, outWidth, kx, stride, padding),
  );
  // A 1 × 1 convolution with stride 1 and no padding mixes whole maps at once.
  const pointwise = kernel === 1 && stride === 1 && padding === 0;
  for (let filter = 0; filter < maps.length; filter += 1) {
    const out = output.data.subarray(filter * plane, (filter + 1) * plane);
    const weights = args.weights(filter);
    const read = maps[filter]!;
    if (pointwise) {
      for (let local = 0; local < read.length; local += 1) {
        const weight = weights[local]!;
        if (weight === 0) continue;
        const base = read[local]! * plane;
        for (let i = 0; i < plane; i += 1) out[i]! += weight * input.data[base + i]!;
      }
    }
    for (let local = 0; local < (pointwise ? 0 : read.length); local += 1) {
      const channel = read[local]!;
      const source = input.data.subarray(channel * height * width, (channel + 1) * height * width);
      for (let ky = 0; ky < kernel; ky += 1) {
        for (let oy = 0; oy < outHeight; oy += 1) {
          const iy = oy * stride + ky - padding;
          if (iy < 0 || iy >= height) continue;
          const rowIn = iy * width;
          const rowOut = oy * outWidth;
          for (let kx = 0; kx < kernel; kx += 1) {
            const weight = weights[(local * kernel + ky) * kernel + kx]!;
            if (weight === 0) continue;
            const [start, end] = columns[kx]!;
            if (stride === 1) {
              const base = rowIn + kx - padding;
              for (let ox = start; ox <= end; ox += 1)
                out[rowOut + ox]! += weight * source[base + ox]!;
            } else {
              const base = rowIn + kx - padding;
              for (let ox = start; ox <= end; ox += 1) {
                out[rowOut + ox]! += weight * source[base + ox * stride]!;
              }
            }
          }
        }
      }
    }
    if (args.bias?.kind === 'map') {
      const value = args.bias.values[filter]!;
      for (let i = 0; i < plane; i += 1) out[i]! += value;
    } else if (args.bias?.kind === 'unit') {
      const values = args.bias.values.subarray(filter * plane, (filter + 1) * plane);
      for (let i = 0; i < plane; i += 1) out[i]! += values[i]!;
    }
  }
  return output;
}

/**
 * Max or average pooling, or LeNet's subsampling, which adds each window before its
 * coefficient and bias are applied. Average pooling counts padding, as PyTorch does.
 */
export function pool(
  input: Tensor,
  op: 'max' | 'average' | 'sum',
  size: number,
  stride: number,
  padding: number,
  outHeight: number,
  outWidth: number,
): Tensor {
  const [channels, height, width] = input.shape as [number, number, number];
  const output = tensor([channels, outHeight, outWidth]);
  for (let channel = 0; channel < channels; channel += 1) {
    const source = input.data.subarray(channel * height * width, (channel + 1) * height * width);
    const base = channel * outHeight * outWidth;
    for (let oy = 0; oy < outHeight; oy += 1) {
      for (let ox = 0; ox < outWidth; ox += 1) {
        let result = op === 'max' ? -Infinity : 0;
        for (let ky = 0; ky < size; ky += 1) {
          const iy = oy * stride + ky - padding;
          if (iy < 0 || iy >= height) continue;
          for (let kx = 0; kx < size; kx += 1) {
            const ix = ox * stride + kx - padding;
            if (ix < 0 || ix >= width) continue;
            const value = source[iy * width + ix]!;
            if (op === 'max') {
              if (value > result) result = value;
            } else result += value;
          }
        }
        output.data[base + oy * outWidth + ox] = op === 'average' ? result / (size * size) : result;
      }
    }
  }
  return output;
}

/** AlexNet's local response normalization across neighbouring channels. */
export function localResponse(input: Tensor): Tensor {
  const [channels, height, width] = input.shape as [number, number, number];
  const plane = height * width;
  const output = tensor(input.shape.slice());
  const half = Math.floor(LOCAL_RESPONSE.size / 2);
  for (let channel = 0; channel < channels; channel += 1) {
    const low = Math.max(0, channel - half);
    const high = Math.min(channels - 1, channel + half);
    for (let i = 0; i < plane; i += 1) {
      let sum = 0;
      for (let other = low; other <= high; other += 1) {
        const value = input.data[other * plane + i]!;
        sum += value * value;
      }
      const scale = (LOCAL_RESPONSE.k + LOCAL_RESPONSE.alpha * sum) ** LOCAL_RESPONSE.beta;
      output.data[channel * plane + i] = input.data[channel * plane + i]! / scale;
    }
  }
  return output;
}

export const NORM_EPSILON = 1e-5;

/**
 * Batch norm for a batch of one example, as in training: each map is normalized by its
 * own mean and variance, then scaled and shifted.
 */
export function batchNorm(input: Tensor, scale: Float32Array, shift: Float32Array): Tensor {
  const output = tensor(input.shape.slice());
  const channels = input.shape[0]!;
  const plane = sizeOf(input.shape.slice(1));
  for (let channel = 0; channel < channels; channel += 1) {
    const values = input.data.subarray(channel * plane, (channel + 1) * plane);
    let mean = 0;
    for (const value of values) mean += value;
    mean /= plane;
    let variance = 0;
    for (const value of values) variance += (value - mean) ** 2;
    variance /= plane;
    // A single value has no spread to normalize, so it passes through as a fresh
    // running average would leave it.
    const factor =
      plane > 1 ? scale[channel]! / Math.sqrt(variance + NORM_EPSILON) : scale[channel]!;
    const center = plane > 1 ? mean : 0;
    const out = output.data.subarray(channel * plane, (channel + 1) * plane);
    for (let i = 0; i < plane; i += 1) out[i] = (values[i]! - center) * factor + shift[channel]!;
  }
  return output;
}

/** Layer norm over the last axis. */
export function layerNorm(input: Tensor, scale: Float32Array, shift: Float32Array): Tensor {
  const width = input.shape[input.shape.length - 1]!;
  const output = tensor(input.shape.slice());
  for (let start = 0; start < input.data.length; start += width) {
    const values = input.data.subarray(start, start + width);
    let mean = 0;
    for (const value of values) mean += value;
    mean /= width;
    let variance = 0;
    for (const value of values) variance += (value - mean) ** 2;
    variance /= width;
    const inverse = 1 / Math.sqrt(variance + NORM_EPSILON);
    for (let i = 0; i < width; i += 1) {
      output.data[start + i] = (values[i]! - mean) * inverse * scale[i]! + shift[i]!;
    }
  }
  return output;
}

/** Rows of `x` ([positions, inputs]) times each weight row, plus a bias. */
export function linear(
  x: Float32Array,
  positions: number,
  inputs: number,
  units: number,
  row: (unit: number, out: Float32Array) => Float32Array,
  bias: Float32Array | null,
): Float32Array {
  const out = new Float32Array(positions * units);
  const scratch = new Float32Array(inputs);
  for (let unit = 0; unit < units; unit += 1) {
    const weights = row(unit, scratch);
    const offset = bias ? bias[unit]! : 0;
    for (let position = 0; position < positions; position += 1) {
      let sum = offset;
      const base = position * inputs;
      for (let i = 0; i < inputs; i += 1) sum += weights[i]! * x[base + i]!;
      out[position * units + unit] = sum;
    }
  }
  return out;
}

/** Squared distance from `x` to each row of `centers`: LeNet-5's radial basis output. */
export function rbf(
  x: Float32Array,
  units: number,
  row: (unit: number, out: Float32Array) => Float32Array,
): Float32Array {
  const out = new Float32Array(units);
  const scratch = new Float32Array(x.length);
  for (let unit = 0; unit < units; unit += 1) {
    const center = row(unit, scratch);
    let sum = 0;
    for (let i = 0; i < x.length; i += 1) sum += (x[i]! - center[i]!) ** 2;
    out[unit] = sum;
  }
  return out;
}

/** Sinusoidal position encodings from the Transformer paper, [positions, width]. */
export function sinusoids(positions: number, width: number): Float32Array {
  const out = new Float32Array(positions * width);
  for (let position = 0; position < positions; position += 1) {
    for (let i = 0; i < width; i += 2) {
      const angle = position / 10000 ** (i / width);
      out[position * width + i] = Math.sin(angle);
      if (i + 1 < width) out[position * width + i + 1] = Math.cos(angle);
    }
  }
  return out;
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export interface RecurrentWeights {
  /** [gates × units, inputs] */
  inputWeights: Float32Array;
  /** [gates × units, units] */
  recurrentWeights: Float32Array;
  inputBias: Float32Array;
  recurrentBias: Float32Array;
}

export interface RecurrentResult {
  /** [positions, units] */
  outputs: Float32Array;
  /** Gate values after their nonlinearity, [positions, gates × units]. */
  gates: Float32Array;
  /** Cell states for LSTMs, [positions, units]. */
  cells: Float32Array | null;
  finalHidden: Float32Array;
  finalCell: Float32Array | null;
}

/**
 * One stacked layer of an LSTM, GRU or simple RNN over a sequence, with PyTorch's gate
 * order: input, forget, cell, output for LSTMs and reset, update, new for GRUs.
 */
export function recurrent(
  cell: 'lstm' | 'gru' | 'simple',
  x: Float32Array,
  positions: number,
  inputs: number,
  units: number,
  weights: RecurrentWeights,
  start: { hidden: Float32Array; cell: Float32Array | null } | null,
): RecurrentResult {
  const gates = { lstm: 4, gru: 3, simple: 1 }[cell];
  const rows = gates * units;
  // Input projections for every position at once, since they do not depend on time.
  const projected = new Float32Array(positions * rows);
  for (let r = 0; r < rows; r += 1) {
    const w = weights.inputWeights.subarray(r * inputs, (r + 1) * inputs);
    const b = weights.inputBias[r]!;
    for (let t = 0; t < positions; t += 1) {
      let sum = b;
      const base = t * inputs;
      for (let i = 0; i < inputs; i += 1) sum += w[i]! * x[base + i]!;
      projected[t * rows + r] = sum;
    }
  }
  const outputs = new Float32Array(positions * units);
  const gateValues = new Float32Array(positions * rows);
  const cells = cell === 'lstm' ? new Float32Array(positions * units) : null;
  let hidden = start ? start.hidden.slice() : new Float32Array(units);
  let memory = cell === 'lstm' ? (start?.cell?.slice() ?? new Float32Array(units)) : null;
  const recurrentSum = new Float32Array(rows);
  for (let t = 0; t < positions; t += 1) {
    for (let r = 0; r < rows; r += 1) {
      const w = weights.recurrentWeights.subarray(r * units, (r + 1) * units);
      let sum = weights.recurrentBias[r]!;
      for (let i = 0; i < units; i += 1) sum += w[i]! * hidden[i]!;
      recurrentSum[r] = sum;
    }
    const pre = projected.subarray(t * rows, (t + 1) * rows);
    const gate = gateValues.subarray(t * rows, (t + 1) * rows);
    const next = new Float32Array(units);
    if (cell === 'lstm') {
      const nextMemory = new Float32Array(units);
      for (let u = 0; u < units; u += 1) {
        const i = sigmoid(pre[u]! + recurrentSum[u]!);
        const f = sigmoid(pre[units + u]! + recurrentSum[units + u]!);
        const g = Math.tanh(pre[2 * units + u]! + recurrentSum[2 * units + u]!);
        const o = sigmoid(pre[3 * units + u]! + recurrentSum[3 * units + u]!);
        gate[u] = i;
        gate[units + u] = f;
        gate[2 * units + u] = g;
        gate[3 * units + u] = o;
        nextMemory[u] = f * memory![u]! + i * g;
        next[u] = o * Math.tanh(nextMemory[u]!);
      }
      memory = nextMemory;
      cells!.set(memory, t * units);
    } else if (cell === 'gru') {
      for (let u = 0; u < units; u += 1) {
        const r = sigmoid(pre[u]! + recurrentSum[u]!);
        const z = sigmoid(pre[units + u]! + recurrentSum[units + u]!);
        const n = Math.tanh(pre[2 * units + u]! + r * recurrentSum[2 * units + u]!);
        gate[u] = r;
        gate[units + u] = z;
        gate[2 * units + u] = n;
        next[u] = (1 - z) * n + z * hidden[u]!;
      }
    } else {
      for (let u = 0; u < units; u += 1) {
        next[u] = Math.tanh(pre[u]! + recurrentSum[u]!);
        gate[u] = next[u]!;
      }
    }
    hidden = next;
    outputs.set(hidden, t * units);
  }
  return {
    outputs,
    gates: gateValues,
    cells,
    finalHidden: hidden,
    finalCell: memory,
  };
}

export interface AttentionWeights {
  /** [3 × width, width]: query, key and value projections stacked, as PyTorch stores them. */
  inProj: Float32Array;
  inBias: Float32Array;
  /** [width, width] */
  outProj: Float32Array;
  outBias: Float32Array;
}

export interface AttentionResult {
  /** [queries, width] */
  output: Float32Array;
  /** [heads, queries, keys] */
  weights: Float32Array;
}

/**
 * Multi-head attention as PyTorch's nn.MultiheadAttention computes it, with an optional
 * causal mask and heads that can be silenced before the output projection.
 */
export function attention(
  queries: Float32Array,
  queryCount: number,
  memory: Float32Array,
  keyCount: number,
  width: number,
  heads: number,
  weights: AttentionWeights,
  causal: boolean,
  silenced: ReadonlySet<number> = new Set(),
): AttentionResult {
  const project = (x: Float32Array, count: number, block: number) => {
    const out = new Float32Array(count * width);
    for (let r = 0; r < width; r += 1) {
      const row = weights.inProj.subarray(
        (block * width + r) * width,
        (block * width + r + 1) * width,
      );
      const bias = weights.inBias[block * width + r]!;
      for (let t = 0; t < count; t += 1) {
        let sum = bias;
        for (let i = 0; i < width; i += 1) sum += row[i]! * x[t * width + i]!;
        out[t * width + r] = sum;
      }
    }
    return out;
  };
  const q = project(queries, queryCount, 0);
  const k = project(memory, keyCount, 1);
  const v = project(memory, keyCount, 2);
  const headWidth = width / heads;
  const scale = 1 / Math.sqrt(headWidth);
  const attended = new Float32Array(queryCount * width);
  const map = new Float32Array(heads * queryCount * keyCount);
  for (let head = 0; head < heads; head += 1) {
    const offset = head * headWidth;
    for (let query = 0; query < queryCount; query += 1) {
      const row = map.subarray(
        (head * queryCount + query) * keyCount,
        (head * queryCount + query + 1) * keyCount,
      );
      for (let key = 0; key < keyCount; key += 1) {
        if (causal && key > query) {
          row[key] = -Infinity;
          continue;
        }
        let sum = 0;
        for (let d = 0; d < headWidth; d += 1) {
          sum += q[query * width + offset + d]! * k[key * width + offset + d]!;
        }
        row[key] = sum * scale;
      }
      softmaxInPlace(row);
      if (silenced.has(head)) continue;
      for (let key = 0; key < keyCount; key += 1) {
        const share = row[key]!;
        if (share === 0) continue;
        for (let d = 0; d < headWidth; d += 1) {
          attended[query * width + offset + d]! += share * v[key * width + offset + d]!;
        }
      }
    }
  }
  const output = new Float32Array(queryCount * width);
  for (let r = 0; r < width; r += 1) {
    const row = weights.outProj.subarray(r * width, (r + 1) * width);
    const bias = weights.outBias[r]!;
    for (let t = 0; t < queryCount; t += 1) {
      let sum = bias;
      for (let i = 0; i < width; i += 1) sum += row[i]! * attended[t * width + i]!;
      output[t * width + r] = sum;
    }
  }
  return { output, weights: map };
}
