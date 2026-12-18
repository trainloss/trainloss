import type { Init, ParameterTensor } from './parameters';
import { fillSpread, seedOf, unit } from './random';

/**
 * Where a tensor's values came from. `carried` is trained values fitted to a size an edit
 * changed.
 */
export type WeightOrigin = 'trained' | 'carried' | 'seeded' | 'designed' | 'fixed';

/** Tensors up to this many values are kept once made; larger ones are made on request. */
const CACHE_LIMIT = 4_000_000;
/** Values kept across all tensors, about 64 MB. */
const CACHE_BUDGET = 16_000_000;

const sizeOf = (shape: readonly number[]) => shape.reduce((total, size) => total * size, 1);

/**
 * Oriented edge, bar and blob filters, the kind a trained first layer learns. Filter `f`
 * picks its orientation from f mod 8, its pattern from the next digit and, for color
 * input, whether it reads brightness or a color difference.
 */
export function designedFilters(shape: readonly number[]): Float32Array {
  const [filters, channels, size] = shape as [number, number, number, number];
  const values = new Float32Array(sizeOf(shape));
  const center = (size - 1) / 2;
  const sigma = Math.max(0.8, size / 4);
  const wavelength = Math.max(2, size * 0.8);
  for (let filter = 0; filter < filters; filter += 1) {
    const angle = (Math.PI * (filter % 8)) / 8;
    const pattern = Math.floor(filter / 8) % 3;
    const color = channels === 3 ? Math.floor(filter / 24) % 4 : 0;
    const kernel = new Float32Array(size * size);
    for (let y = 0; y < size; y += 1) {
      for (let x = 0; x < size; x += 1) {
        const dx = x - center;
        const dy = y - center;
        const along = dx * Math.cos(angle) + dy * Math.sin(angle);
        const radius = dx * dx + dy * dy;
        const envelope = Math.exp(-radius / (2 * sigma * sigma));
        let value: number;
        if (pattern === 0) value = envelope * Math.sin((2 * Math.PI * along) / wavelength);
        else if (pattern === 1) value = envelope * Math.cos((2 * Math.PI * along) / wavelength);
        else value = envelope - 0.5 * Math.exp(-radius / (8 * sigma * sigma));
        kernel[y * size + x] = value;
      }
    }
    // Zero mean, so flat regions give no response.
    const mean = kernel.reduce((sum, value) => sum + value, 0) / kernel.length;
    for (let index = 0; index < kernel.length; index += 1) kernel[index]! -= mean;
    // Brightness, red against green, blue against yellow, then brightness again.
    const weights =
      channels === 3
        ? [
            [1, 1, 1],
            [1, -1, 0],
            [-0.5, -0.5, 1],
            [1, 1, 1],
          ][color]!
        : Array.from({ length: channels }, () => 1);
    let norm = 0;
    for (let channel = 0; channel < channels; channel += 1) {
      for (const value of kernel) norm += (value * weights[channel]!) ** 2;
    }
    // A norm of √2 keeps a unit-variance input at unit variance after a ReLU.
    const scale = norm > 0 ? Math.SQRT2 / Math.sqrt(norm) : 0;
    for (let channel = 0; channel < channels; channel += 1) {
      const offset = (filter * channels + channel) * size * size;
      for (let index = 0; index < kernel.length; index += 1) {
        values[offset + index] = kernel[index]! * weights[channel]! * scale;
      }
    }
  }
  return values;
}

function generate(
  init: Init,
  key: string,
  shape: readonly number[],
  start: number,
  out: Float32Array,
) {
  const seed = seedOf(key);
  switch (init.kind) {
    case 'random':
      fillSpread(seed, start, init.std, out);
      return;
    case 'constant':
      out.fill(init.value);
      return;
    case 'signs':
      for (let index = 0; index < out.length; index += 1) {
        out[index] = unit(seed, start + index) < 0.5 ? -1 : 1;
      }
      return;
    case 'wiring': {
      const signs = seedOf(`${key}:sign`);
      for (let index = 0; index < out.length; index += 1) {
        const at = start + index;
        out[index] = unit(seed, at) < init.density ? (unit(signs, at) < 0.5 ? -1 : 1) : 0;
      }
      return;
    }
    case 'edges':
      out.set(designedFilters(shape).subarray(start, start + out.length));
      return;
  }
}

/** Whether values came from training, as trained or fitted to an edited size. */
export function isTrained(origin: WeightOrigin): boolean {
  return origin === 'trained' || origin === 'carried';
}

/** A trained tensor with the shape it was trained at. */
export interface TrainedTensor {
  shape: readonly number[];
  values: Float32Array;
}

/**
 * A trained tensor fitted to the shape an edit gave it, or null when the edit changed its
 * number of axes. Along the first axis, a layer's units or filters, added entries copy
 * trained ones and removed ones are dropped. Along the second, the values each unit
 * reads, added entries start at zero, so a unit reading a map or unit an edit added
 * computes what it did. Other axes, such as a kernel's rows and columns, keep what fits
 * and repeat it.
 */
export function fitTrained(source: TrainedTensor, shape: readonly number[]): Float32Array | null {
  const rank = shape.length;
  if (source.shape.length !== rank) return null;
  const out = new Float32Array(sizeOf(shape));
  const strides = new Array<number>(rank);
  let stride = 1;
  for (let axis = rank - 1; axis >= 0; axis -= 1) {
    strides[axis] = stride;
    stride *= source.shape[axis]!;
  }
  for (let flat = 0; flat < out.length; flat += 1) {
    let rest = flat;
    let from = 0;
    let added = false;
    for (let axis = rank - 1; axis >= 0; axis -= 1) {
      const size = shape[axis]!;
      const index = rest % size;
      rest = (rest - index) / size;
      const old = source.shape[axis]!;
      if (axis === 1 && index >= old) added = true;
      from += (index % old) * strides[axis]!;
    }
    out[flat] = added ? 0 : source.values[from]!;
  }
  return out;
}

/**
 * Trained tensors for an edited network: unchanged tensors as they are, and resized ones
 * fitted by `fitTrained`, whose keys come back in `carried`.
 */
export function fitTrainedTensors(
  trained: ReadonlyMap<string, TrainedTensor>,
  parameters: readonly ParameterTensor[],
): { tensors: Map<string, Float32Array>; carried: Set<string> } {
  const tensors = new Map<string, Float32Array>();
  const carried = new Set<string>();
  for (const tensor of parameters) {
    const source = trained.get(tensor.key);
    if (!source) continue;
    if (sizeOf(tensor.shape) === source.values.length && sameShape(tensor.shape, source.shape)) {
      tensors.set(tensor.key, source.values);
      continue;
    }
    const fitted = fitTrained(source, tensor.shape);
    if (fitted) {
      tensors.set(tensor.key, fitted);
      carried.add(tensor.key);
    }
  }
  return { tensors, carried };
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((size, axis) => size === b[axis]);
}

/**
 * The values of every tensor in a network: trained values where they fit the tensor, and
 * deterministic untrained values everywhere else.
 */
export class NetworkWeights {
  readonly byKey: ReadonlyMap<string, ParameterTensor>;
  private readonly trained = new Map<string, Float32Array>();
  private readonly cache = new Map<string, Float32Array>();
  private cached = 0;

  constructor(
    readonly parameters: readonly ParameterTensor[],
    trained: ReadonlyMap<string, Float32Array> = new Map(),
    /** Says how the trained values were made, for the Weights view. */
    readonly trainedNote: string | null = null,
    /** Trained tensors fitted to a size an edit changed. */
    private readonly carried: ReadonlySet<string> = new Set(),
  ) {
    this.byKey = new Map(parameters.map((tensor) => [tensor.key, tensor]));
    for (const [key, values] of trained) {
      const tensor = this.byKey.get(key);
      // A tensor whose size changed with an edit starts untrained.
      if (tensor && sizeOf(tensor.shape) === values.length) this.trained.set(key, values);
    }
  }

  has(key: string): boolean {
    return this.byKey.has(key);
  }

  tensor(key: string): ParameterTensor {
    const tensor = this.byKey.get(key);
    if (!tensor) throw new Error(`No tensor ${key}`);
    return tensor;
  }

  origin(key: string): WeightOrigin {
    if (this.trained.has(key)) return this.carried.has(key) ? 'carried' : 'trained';
    const init = this.tensor(key).init;
    if (init.kind === 'wiring') return 'fixed';
    if (init.kind === 'edges') return 'designed';
    return 'seeded';
  }

  /** True when any tensor holds trained values. */
  get anyTrained(): boolean {
    return this.trained.size > 0;
  }

  size(key: string): number {
    return sizeOf(this.tensor(key).shape);
  }

  /** All of a tensor's values. Large untrained tensors are made each time. */
  values(key: string): Float32Array {
    const trained = this.trained.get(key);
    if (trained) return trained;
    const cached = this.cache.get(key);
    if (cached) return cached;
    const tensor = this.tensor(key);
    const out = new Float32Array(sizeOf(tensor.shape));
    generate(tensor.init, key, tensor.shape, 0, out);
    if (out.length <= CACHE_LIMIT && this.cached + out.length <= CACHE_BUDGET) {
      this.cache.set(key, out);
      this.cached += out.length;
    }
    return out;
  }

  /** Values from `start` on, `out.length` of them. */
  slice(key: string, start: number, out: Float32Array): Float32Array {
    const trained = this.trained.get(key);
    if (trained) {
      out.set(trained.subarray(start, start + out.length));
      return out;
    }
    const cached = this.cache.get(key);
    if (cached) {
      out.set(cached.subarray(start, start + out.length));
      return out;
    }
    const tensor = this.tensor(key);
    // Designed filters are made whole; everything else can start at any index.
    if (tensor.init.kind === 'edges') {
      out.set(this.values(key).subarray(start, start + out.length));
      return out;
    }
    generate(tensor.init, key, tensor.shape, start, out);
    return out;
  }

  /** Row `row` of a tensor whose first axis counts rows. */
  row(key: string, row: number, out?: Float32Array): Float32Array {
    const tensor = this.tensor(key);
    const length = sizeOf(tensor.shape.slice(1));
    return this.slice(key, row * length, out ?? new Float32Array(length));
  }

  value(key: string, index: number): number {
    return this.slice(key, index, new Float32Array(1))[0]!;
  }

  /** The trained values, for saving a copy next to a notebook. */
  trainedTensors(): ReadonlyMap<string, Float32Array> {
    return this.trained;
  }
}
