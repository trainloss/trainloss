/**
 * The arithmetic of a small transformer and its gradients, in plain loops. A tensor is a
 * matrix of rows by columns. An operation run with a tape writes down how to send the
 * gradient of its result back to its inputs; `Tape.backward` replays those steps in
 * reverse, which is backpropagation.
 */

export class Tensor {
  readonly data: Float64Array;
  /** The gradient, for tensors that need one; null otherwise. */
  readonly grad: Float64Array | null;

  constructor(
    readonly rows: number,
    readonly cols: number,
    data?: Float64Array,
    grad?: Float64Array | null,
  ) {
    this.data = data ?? new Float64Array(rows * cols);
    this.grad = grad ?? null;
  }

  row(index: number): Float64Array {
    return this.data.subarray(index * this.cols, (index + 1) * this.cols);
  }
}

export class Tape {
  private readonly steps: (() => void)[] = [];

  push(step: () => void): void {
    this.steps.push(step);
  }

  /** Sends the gradient of a one-number loss back through every operation. */
  backward(loss: Tensor): void {
    loss.grad![0] = 1;
    for (let i = this.steps.length - 1; i >= 0; i -= 1) this.steps[i]!();
  }
}

/** A result that needs a gradient when a tape is running and any input has one. */
function output(tape: Tape | null, rows: number, cols: number, ...inputs: (Tensor | null)[]) {
  const track = tape !== null && inputs.some((input) => input?.grad);
  return new Tensor(rows, cols, undefined, track ? new Float64Array(rows * cols) : null);
}

/** y = x · Wᵀ + b, for W of [outputs × inputs], as PyTorch's Linear stores it. */
export function linear(tape: Tape | null, x: Tensor, w: Tensor, b: Tensor | null): Tensor {
  const n = x.rows;
  const inputs = x.cols;
  const outputs = w.rows;
  const y = output(tape, n, outputs, x, w, b);
  const X = x.data;
  const W = w.data;
  const Y = y.data;
  for (let i = 0; i < n; i += 1) {
    for (let k = 0; k < outputs; k += 1) {
      let total = b ? b.data[k]! : 0;
      const xi = i * inputs;
      const wk = k * inputs;
      for (let j = 0; j < inputs; j += 1) total += X[xi + j]! * W[wk + j]!;
      Y[i * outputs + k] = total;
    }
  }
  if (y.grad && tape) {
    tape.push(() => {
      const G = y.grad!;
      for (let i = 0; i < n; i += 1) {
        for (let k = 0; k < outputs; k += 1) {
          const g = G[i * outputs + k]!;
          if (g === 0) continue;
          const xi = i * inputs;
          const wk = k * inputs;
          if (x.grad) for (let j = 0; j < inputs; j += 1) x.grad[xi + j]! += g * W[wk + j]!;
          if (w.grad) for (let j = 0; j < inputs; j += 1) w.grad[wk + j]! += g * X[xi + j]!;
          if (b?.grad) b.grad[k]! += g;
        }
      }
    });
  }
  return y;
}

/** The rows of a table at the given indices. */
export function gather(tape: Tape | null, table: Tensor, indices: readonly number[]): Tensor {
  const width = table.cols;
  const y = output(tape, indices.length, width, table);
  indices.forEach((index, i) => y.data.set(table.row(index), i * width));
  if (y.grad && tape) {
    tape.push(() => {
      indices.forEach((index, i) => {
        for (let j = 0; j < width; j += 1)
          table.grad![index * width + j]! += y.grad![i * width + j]!;
      });
    });
  }
  return y;
}

/** The same row added to every row of x. */
export function addRow(tape: Tape | null, x: Tensor, row: Tensor): Tensor {
  const y = output(tape, x.rows, x.cols, x, row);
  for (let i = 0; i < x.data.length; i += 1) y.data[i] = x.data[i]! + row.data[i % x.cols]!;
  if (y.grad && tape) {
    tape.push(() => {
      for (let i = 0; i < x.data.length; i += 1) {
        if (x.grad) x.grad[i]! += y.grad![i]!;
        if (row.grad) row.grad[i % x.cols]! += y.grad![i]!;
      }
    });
  }
  return y;
}

export function add(tape: Tape | null, a: Tensor, b: Tensor): Tensor {
  const y = output(tape, a.rows, a.cols, a, b);
  for (let i = 0; i < a.data.length; i += 1) y.data[i] = a.data[i]! + b.data[i]!;
  if (y.grad && tape) {
    tape.push(() => {
      for (let i = 0; i < a.data.length; i += 1) {
        if (a.grad) a.grad[i]! += y.grad![i]!;
        if (b.grad) b.grad[i]! += y.grad![i]!;
      }
    });
  }
  return y;
}

export function multiply(tape: Tape | null, a: Tensor, b: Tensor): Tensor {
  const y = output(tape, a.rows, a.cols, a, b);
  for (let i = 0; i < a.data.length; i += 1) y.data[i] = a.data[i]! * b.data[i]!;
  if (y.grad && tape) {
    tape.push(() => {
      for (let i = 0; i < a.data.length; i += 1) {
        if (a.grad) a.grad[i]! += y.grad![i]! * b.data[i]!;
        if (b.grad) b.grad[i]! += y.grad![i]! * a.data[i]!;
      }
    });
  }
  return y;
}

export type NormKind = 'layer' | 'rms';

/**
 * Normalizes each run of `group` numbers in every row: layer norm to a mean of 0 and a
 * variance of 1, RMS norm to a root mean square of 1. Then each place is scaled by its
 * weight and shifted by its bias; the weight has `group` numbers, shared by every run.
 */
export function norm(
  tape: Tape | null,
  x: Tensor,
  weight: Tensor,
  bias: Tensor | null,
  kind: NormKind,
  eps: number,
  group = x.cols,
): Tensor {
  const runs = x.data.length / group;
  const y = output(tape, x.rows, x.cols, x, weight, bias);
  const scaled = new Float64Array(x.data.length);
  const inverse = new Float64Array(runs);
  for (let r = 0; r < runs; r += 1) {
    const start = r * group;
    let mean = 0;
    if (kind === 'layer') {
      for (let j = 0; j < group; j += 1) mean += x.data[start + j]!;
      mean /= group;
    }
    let spread = 0;
    for (let j = 0; j < group; j += 1) {
      const d = x.data[start + j]! - mean;
      spread += d * d;
    }
    const inv = 1 / Math.sqrt(spread / group + eps);
    inverse[r] = inv;
    for (let j = 0; j < group; j += 1) {
      const s = (x.data[start + j]! - mean) * inv;
      scaled[start + j] = s;
      y.data[start + j] = s * weight.data[j]! + (bias ? bias.data[j]! : 0);
    }
  }
  if (y.grad && tape) {
    tape.push(() => {
      const G = y.grad!;
      for (let r = 0; r < runs; r += 1) {
        const start = r * group;
        let meanD = 0;
        let meanDS = 0;
        for (let j = 0; j < group; j += 1) {
          const g = G[start + j]!;
          const s = scaled[start + j]!;
          if (weight.grad) weight.grad[j]! += g * s;
          if (bias?.grad) bias.grad[j]! += g;
          const d = g * weight.data[j]!;
          meanD += d;
          meanDS += d * s;
        }
        meanD /= group;
        meanDS /= group;
        if (!x.grad) continue;
        for (let j = 0; j < group; j += 1) {
          const d = G[start + j]! * weight.data[j]!;
          const s = scaled[start + j]!;
          x.grad[start + j]! += inverse[r]! * (d - (kind === 'layer' ? meanD : 0) - s * meanDS);
        }
      }
    });
  }
  return y;
}

export type Activation = 'gelu' | 'gelu_tanh' | 'silu' | 'relu' | 'quick_gelu';

/** The error function, to about 1e-7 (Abramowitz and Stegun 7.1.26). */
export function erf(value: number): number {
  const sign = value < 0 ? -1 : 1;
  const x = Math.abs(value);
  const t = 1 / (1 + 0.3275911 * x);
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-x * x);
  return sign * y;
}

const TANH_C = Math.sqrt(2 / Math.PI);

function sigmoid(value: number): number {
  return 1 / (1 + Math.exp(-value));
}

/** An activation and its slope at the same point. */
export function activate(kind: Activation, z: number): [number, number] {
  switch (kind) {
    case 'gelu': {
      const cdf = 0.5 * (1 + erf(z / Math.SQRT2));
      const pdf = Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
      return [z * cdf, cdf + z * pdf];
    }
    case 'gelu_tanh': {
      const u = TANH_C * (z + 0.044715 * z ** 3);
      const t = Math.tanh(u);
      const du = TANH_C * (1 + 3 * 0.044715 * z * z);
      return [0.5 * z * (1 + t), 0.5 * (1 + t) + 0.5 * z * (1 - t * t) * du];
    }
    case 'silu': {
      const s = sigmoid(z);
      return [z * s, s * (1 + z * (1 - s))];
    }
    case 'relu':
      return [Math.max(0, z), z > 0 ? 1 : 0];
    case 'quick_gelu': {
      const s = sigmoid(1.702 * z);
      return [z * s, s + 1.702 * z * s * (1 - s)];
    }
  }
}

export function activation(tape: Tape | null, x: Tensor, kind: Activation): Tensor {
  const y = output(tape, x.rows, x.cols, x);
  const slopes = new Float64Array(x.data.length);
  for (let i = 0; i < x.data.length; i += 1) {
    const [value, slope] = activate(kind, x.data[i]!);
    y.data[i] = value;
    slopes[i] = slope;
  }
  if (y.grad && tape) {
    tape.push(() => {
      for (let i = 0; i < x.data.length; i += 1) x.grad![i]! += y.grad![i]! * slopes[i]!;
    });
  }
  return y;
}

/**
 * Rotary position embedding: in each head, the first `dims` numbers are turned in pairs
 * (i, i + dims/2) by the angles whose cosines and sines are given per position, as
 * `rotate_half` in Transformers does. The rest are left as they are.
 */
export function rotate(
  tape: Tape | null,
  x: Tensor,
  heads: number,
  headDim: number,
  dims: number,
  cos: Float64Array,
  sin: Float64Array,
): Tensor {
  const y = output(tape, x.rows, x.cols, x);
  const half = dims / 2;
  y.data.set(x.data);
  for (let i = 0; i < x.rows; i += 1) {
    for (let h = 0; h < heads; h += 1) {
      const base = i * x.cols + h * headDim;
      for (let j = 0; j < half; j += 1) {
        const a = x.data[base + j]!;
        const b = x.data[base + j + half]!;
        y.data[base + j] = a * cos[i * dims + j]! - b * sin[i * dims + j]!;
        y.data[base + j + half] = b * cos[i * dims + j + half]! + a * sin[i * dims + j + half]!;
      }
    }
  }
  if (y.grad && tape) {
    tape.push(() => {
      const G = y.grad!;
      for (let i = 0; i < x.rows; i += 1) {
        for (let h = 0; h < heads; h += 1) {
          const base = i * x.cols + h * headDim;
          for (let j = dims; j < headDim; j += 1) x.grad![base + j]! += G[base + j]!;
          for (let j = 0; j < half; j += 1) {
            const ga = G[base + j]!;
            const gb = G[base + j + half]!;
            x.grad![base + j]! += ga * cos[i * dims + j]! + gb * sin[i * dims + j + half]!;
            x.grad![base + j + half]! += -ga * sin[i * dims + j]! + gb * cos[i * dims + j + half]!;
          }
        }
      }
    });
  }
  return y;
}

export interface AttentionResult {
  /** Each head's mix of values, side by side: [tokens × heads · headDim]. */
  mixed: Tensor;
  /** Scaled scores and shares, [head][query][key]; keys a query cannot see are 0. */
  scores: Float64Array;
  probs: Float64Array;
}

/**
 * Scaled dot-product attention. Query head h reads key and value head
 * h ÷ (heads ÷ kvHeads). `sees(i, j)` says whether query i may read key j. Silenced heads
 * still score and share, but pass on zeros.
 */
export function attention(
  tape: Tape | null,
  q: Tensor,
  k: Tensor,
  v: Tensor,
  shape: { heads: number; kvHeads: number; headDim: number; scale: number },
  sees: (query: number, key: number) => boolean,
  silenced: ReadonlySet<number> = new Set(),
): AttentionResult {
  const { heads, kvHeads, headDim, scale } = shape;
  const n = q.rows;
  const group = heads / kvHeads;
  const mixed = output(tape, n, heads * headDim, q, k, v);
  const scores = new Float64Array(heads * n * n);
  const probs = new Float64Array(heads * n * n);
  for (let h = 0; h < heads; h += 1) {
    const g = Math.floor(h / group);
    for (let i = 0; i < n; i += 1) {
      const at = (h * n + i) * n;
      let top = -Infinity;
      for (let j = 0; j < n; j += 1) {
        if (!sees(i, j)) continue;
        let total = 0;
        for (let d = 0; d < headDim; d += 1)
          total += q.data[i * q.cols + h * headDim + d]! * k.data[j * k.cols + g * headDim + d]!;
        scores[at + j] = total * scale;
        top = Math.max(top, total * scale);
      }
      let sum = 0;
      for (let j = 0; j < n; j += 1) {
        if (!sees(i, j)) continue;
        const e = Math.exp(scores[at + j]! - top);
        probs[at + j] = e;
        sum += e;
      }
      for (let j = 0; j < n; j += 1) probs[at + j]! /= sum;
      if (silenced.has(h)) continue;
      for (let d = 0; d < headDim; d += 1) {
        let total = 0;
        for (let j = 0; j < n; j += 1)
          total += probs[at + j]! * v.data[j * v.cols + g * headDim + d]!;
        mixed.data[i * mixed.cols + h * headDim + d] = total;
      }
    }
  }
  if (mixed.grad && tape) {
    tape.push(() => {
      const G = mixed.grad!;
      const dp = new Float64Array(n);
      for (let h = 0; h < heads; h += 1) {
        if (silenced.has(h)) continue;
        const g = Math.floor(h / group);
        for (let i = 0; i < n; i += 1) {
          const at = (h * n + i) * n;
          let weighted = 0;
          for (let j = 0; j < n; j += 1) {
            const p = probs[at + j]!;
            let total = 0;
            for (let d = 0; d < headDim; d += 1) {
              const go = G[i * mixed.cols + h * headDim + d]!;
              total += go * v.data[j * v.cols + g * headDim + d]!;
              if (v.grad) v.grad[j * v.cols + g * headDim + d]! += p * go;
            }
            dp[j] = total;
            weighted += p * total;
          }
          for (let j = 0; j < n; j += 1) {
            const p = probs[at + j]!;
            if (p === 0) continue;
            const ds = p * (dp[j]! - weighted) * scale;
            for (let d = 0; d < headDim; d += 1) {
              if (q.grad)
                q.grad[i * q.cols + h * headDim + d]! += ds * k.data[j * k.cols + g * headDim + d]!;
              if (k.grad)
                k.grad[j * k.cols + g * headDim + d]! += ds * q.data[i * q.cols + h * headDim + d]!;
            }
          }
        }
      }
    });
  }
  return { mixed, scores, probs };
}

/** The log of the sum of e to each number, without overflow. */
export function logSumExp(values: ArrayLike<number>): number {
  let top = -Infinity;
  for (let i = 0; i < values.length; i += 1) top = Math.max(top, values[i]!);
  let total = 0;
  for (let i = 0; i < values.length; i += 1) total += Math.exp(values[i]! - top);
  return top + Math.log(total);
}

/**
 * Cross-entropy: the sum over the rows that have a target of −log p(target), where p is
 * the softmax of the row's scores, divided by `divisor`: by default the number of such
 * rows, which makes it their average.
 */
export function crossEntropy(
  tape: Tape | null,
  logits: Tensor,
  targets: readonly (number | null)[],
  divisor?: number,
): Tensor {
  const loss = output(tape, 1, 1, logits);
  const width = logits.cols;
  const rows = targets.flatMap((target, i) => (target === null ? [] : [i]));
  const logTotals = new Float64Array(logits.rows);
  let total = 0;
  for (const i of rows) {
    logTotals[i] = logSumExp(logits.row(i));
    total += logTotals[i]! - logits.data[i * width + targets[i]!]!;
  }
  const by = divisor ?? Math.max(1, rows.length);
  loss.data[0] = rows.length ? total / by : 0;
  if (loss.grad && tape) {
    tape.push(() => {
      const g = loss.grad![0]! / by;
      for (const i of rows) {
        for (let j = 0; j < width; j += 1) {
          const p = Math.exp(logits.data[i * width + j]! - logTotals[i]!);
          logits.grad![i * width + j]! += g * (p - (j === targets[i] ? 1 : 0));
        }
      }
    });
  }
  return loss;
}
