import {
  gelu,
  inputMaps,
  LOCAL_RESPONSE,
  moduleNames,
  NORM_EPSILON,
  SCALED_TANH,
  usesMapConv,
  type Activation,
  type ConvLayer,
  type DenseLayer,
  type NetworkSpec,
  type NetworkWeights,
  type PassStep,
  type PoolLayer,
} from '@trainloss/models';

/**
 * The arithmetic behind one unit of a step, rebuilt from the step's input and the
 * weights, so the inside view can show each multiplication and check it against the
 * value the pass recorded.
 */

export interface Term {
  /** Where the input value sits, such as "map 2, row 4, column 7". */
  place: string;
  input: number;
  weight: number;
  product: number;
}

export interface WeightedSum {
  terms: Term[];
  sum: number;
  bias: number | null;
  z: number;
  activation: Activation | undefined;
  output: number;
}

export function activateValue(z: number, activation: Activation | undefined): number {
  switch (activation) {
    case 'relu':
      return Math.max(0, z);
    case 'sigmoid':
      return 1 / (1 + Math.exp(-z));
    case 'tanh':
      return Math.tanh(z);
    case 'scaled-tanh':
      return SCALED_TANH.a * Math.tanh(SCALED_TANH.s * z);
    case 'gelu':
      return gelu(z);
    case 'threshold':
      return z > 0 ? 1 : 0;
    default:
      return z;
  }
}

/** The formula an activation applies, in words and symbols. */
export function activationFormula(activation: Activation | undefined): string | null {
  switch (activation) {
    case 'relu':
      return 'ReLU: max(0, z)';
    case 'sigmoid':
      return 'Sigmoid: 1 / (1 + e^−z)';
    case 'tanh':
      return 'tanh(z)';
    case 'scaled-tanh':
      return 'Scaled tanh: 1.7159 · tanh(2z / 3)';
    case 'gelu':
      return 'GELU: z · Φ(z)';
    case 'threshold':
      return 'Threshold: 1 if z > 0, else 0';
    case 'softmax':
      return 'Softmax: e^z / Σ e^z over all outputs';
    case 'rbf':
      return 'Distance: Σ (x − c)² to each class pattern';
    default:
      return null;
  }
}

function sumTerms(terms: Term[]): number {
  return terms.reduce((total, term) => total + term.product, 0);
}

export interface ConvCalculation extends WeightedSum {
  /** Input maps the filter reads. */
  maps: number[];
  /** The window in input coordinates, which may reach into the padding. */
  window: { x: number; y: number; size: number };
  kernel: number;
  /** The filter's weights: maps × kernel × kernel. */
  weights: Float32Array;
}

export function convUnit(
  spec: NetworkSpec,
  step: PassStep,
  weights: NetworkWeights,
  filter: number,
  y: number,
  x: number,
): ConvCalculation {
  const layer = spec.layers[step.layer] as ConvLayer;
  const name = moduleNames(spec)[step.layer]!;
  const input = step.input!;
  const [channels, height, width] = input.shape as [number, number, number];
  const maps = inputMaps(layer, channels)[filter]!;
  const k = layer.kernel;
  const stride = layer.stride ?? 1;
  const padding = layer.padding ?? 0;
  const mapConv = usesMapConv(layer);
  const kernelWeights = mapConv
    ? weights.values(`${name}.filters.${filter}.weight`)
    : weights
        .values(`${name}.weight`)
        .subarray(filter * maps.length * k * k, (filter + 1) * maps.length * k * k);
  const terms: Term[] = [];
  const top = y * stride - padding;
  const left = x * stride - padding;
  maps.forEach((channel, local) => {
    for (let ky = 0; ky < k; ky += 1) {
      for (let kx = 0; kx < k; kx += 1) {
        const iy = top + ky;
        const ix = left + kx;
        const inside = iy >= 0 && iy < height && ix >= 0 && ix < width;
        const value = inside ? input.data[(channel * height + iy) * width + ix]! : 0;
        const weight = kernelWeights[(local * k + ky) * k + kx]!;
        terms.push({
          place: `map ${channel + 1}, row ${iy + 1}, column ${ix + 1}${inside ? '' : ' (padding)'}`,
          input: value,
          weight,
          product: value * weight,
        });
      }
    }
  });
  const bias = layer.bias ?? 'map';
  let biasValue: number | null = null;
  if (bias === 'map') {
    biasValue = mapConv
      ? weights.values(`${name}.filters.${filter}.bias`)[0]!
      : weights.values(`${name}.bias`)[filter]!;
  } else if (bias === 'unit') {
    const [, outHeight, outWidth] = step.output.shape as [number, number, number];
    biasValue = weights.values(`${name}.bias`)[(filter * outHeight + y) * outWidth + x]!;
  }
  const sum = sumTerms(terms);
  const z = sum + (biasValue ?? 0);
  return {
    terms,
    sum,
    bias: biasValue,
    z,
    activation: layer.activation,
    output: activateValue(z, layer.activation),
    maps,
    window: { x: left, y: top, size: k },
    kernel: k,
    weights: kernelWeights,
  };
}

export interface DenseCalculation extends WeightedSum {
  /** The unit's weights, one per input value, for drawing in the input's shape. */
  row: Float32Array;
  distance: boolean;
}

export function denseUnit(
  spec: NetworkSpec,
  step: PassStep,
  weights: NetworkWeights,
  unit: number,
  position = 0,
): DenseCalculation {
  const layer = spec.layers[step.layer] as DenseLayer;
  const names = moduleNames(spec);
  const name = names[step.layer]!;
  const input = step.input!;
  const sequence = step.sequence;
  const width = sequence ? input.shape[1]! : input.data.length;
  const values = sequence
    ? input.data.subarray(position * width, (position + 1) * width)
    : input.data;
  const shared = layer.shares ? spec.layers.findIndex((other) => other.name === layer.shares) : -1;
  const key =
    shared >= 0
      ? `${names[shared]}.weight`
      : layer.activation === 'rbf'
        ? `${name}.centers`
        : `${name}.weight`;
  const row = weights.row(key, unit);
  const place = (index: number) => {
    if (input.shape.length === 3 && !sequence) {
      const [, height, mapWidth] = input.shape as [number, number, number];
      const map = Math.floor(index / (height * mapWidth));
      const rest = index % (height * mapWidth);
      return `map ${map + 1}, row ${Math.floor(rest / mapWidth) + 1}, column ${(rest % mapWidth) + 1}`;
    }
    return `input ${index + 1}`;
  };
  const distance = layer.activation === 'rbf';
  const terms: Term[] = Array.from(values, (value, index) => ({
    place: place(index),
    input: value,
    weight: row[index]!,
    product: distance ? (value - row[index]!) ** 2 : value * row[index]!,
  }));
  const sum = sumTerms(terms);
  const bias = !distance && (layer.bias ?? true) ? weights.values(`${name}.bias`)[unit]! : null;
  const z = sum + (bias ?? 0);
  return {
    terms,
    sum,
    bias,
    z,
    activation: layer.activation,
    output: layer.activation === 'softmax' || distance ? z : activateValue(z, layer.activation),
    row,
    distance,
  };
}

export interface PoolCalculation {
  op: PoolLayer['op'];
  values: { value: number; inside: boolean }[];
  size: number;
  result: number;
  coef: number | null;
  bias: number | null;
  activation: Activation | undefined;
  output: number;
  window: { x: number; y: number; size: number };
}

export function poolUnit(
  spec: NetworkSpec,
  step: PassStep,
  weights: NetworkWeights,
  channel: number,
  y: number,
  x: number,
): PoolCalculation {
  const layer = spec.layers[step.layer] as PoolLayer;
  const name = moduleNames(spec)[step.layer]!;
  const input = step.input!;
  const [, height, width] = input.shape as [number, number, number];
  const stride = layer.stride ?? layer.size;
  const padding = layer.padding ?? 0;
  const top = y * stride - padding;
  const left = x * stride - padding;
  const values: { value: number; inside: boolean }[] = [];
  for (let ky = 0; ky < layer.size; ky += 1) {
    for (let kx = 0; kx < layer.size; kx += 1) {
      const iy = top + ky;
      const ix = left + kx;
      const inside = iy >= 0 && iy < height && ix >= 0 && ix < width;
      values.push({
        value: inside ? input.data[(channel * height + iy) * width + ix]! : 0,
        inside,
      });
    }
  }
  const real = values.filter((entry) => entry.inside).map((entry) => entry.value);
  const total = values.reduce((sum, entry) => sum + entry.value, 0);
  let result: number;
  if (layer.op === 'max') result = Math.max(...real);
  else if (layer.op === 'average') result = total / (layer.size * layer.size);
  else result = total;
  let coef: number | null = null;
  let bias: number | null = null;
  let z = result;
  if (layer.op === 'subsample') {
    coef = weights.values(`${name}.coef`)[channel]!;
    bias = weights.values(`${name}.bias`)[channel]!;
    z = result * coef + bias;
  }
  return {
    op: layer.op,
    values,
    size: layer.size,
    result,
    coef,
    bias,
    activation: layer.activation,
    output: activateValue(z, layer.activation),
    window: { x: left, y: top, size: layer.size },
  };
}

export interface NormCalculation {
  op: 'batch' | 'layer' | 'local-response';
  input: number;
  /** Mean and variance the value is normalized with (batch and layer norm). */
  mean: number | null;
  variance: number | null;
  /** Sum of squares over neighbouring maps (local response). */
  neighbours: { map: number; value: number }[];
  scale: number | null;
  shift: number | null;
  output: number;
}

export function normUnit(
  spec: NetworkSpec,
  step: PassStep,
  weights: NetworkWeights,
  channel: number,
  index: number,
): NormCalculation {
  const layer = spec.layers[step.layer]!;
  if (layer.kind !== 'norm') throw new Error('Not a norm layer');
  const name = moduleNames(spec)[step.layer]!;
  const input = step.input!;
  const sequence = step.sequence;
  if (layer.op === 'local-response') {
    const [channels, height, width] = input.shape as [number, number, number];
    const plane = height * width;
    const half = Math.floor(LOCAL_RESPONSE.size / 2);
    const neighbours: { map: number; value: number }[] = [];
    for (
      let other = Math.max(0, channel - half);
      other <= Math.min(channels - 1, channel + half);
      other += 1
    ) {
      neighbours.push({ map: other, value: input.data[other * plane + index]! });
    }
    const value = input.data[channel * plane + index]!;
    const squares = neighbours.reduce((sum, entry) => sum + entry.value ** 2, 0);
    return {
      op: 'local-response',
      input: value,
      mean: null,
      variance: null,
      neighbours,
      scale: null,
      shift: null,
      output: value / (LOCAL_RESPONSE.k + LOCAL_RESPONSE.alpha * squares) ** LOCAL_RESPONSE.beta,
    };
  }
  // Batch norm normalizes one map over its positions; layer norm one position over its features.
  let group: Float32Array;
  let at: number;
  let feature: number;
  if (layer.op === 'batch') {
    const plane = input.data.length / input.shape[0]!;
    group = input.data.subarray(channel * plane, (channel + 1) * plane);
    at = index;
    feature = channel;
  } else {
    const width = input.shape[input.shape.length - 1]!;
    const row = sequence ? channel : 0;
    group = input.data.subarray(row * width, (row + 1) * width);
    at = index;
    feature = index;
  }
  const mean = group.reduce((sum, value) => sum + value, 0) / group.length;
  const variance = group.reduce((sum, value) => sum + (value - mean) ** 2, 0) / group.length;
  const scale = weights.values(`${name}.weight`)[feature]!;
  const shift = weights.values(`${name}.bias`)[feature]!;
  const value = group[at]!;
  const normalized = group.length > 1 ? (value - mean) / Math.sqrt(variance + NORM_EPSILON) : value;
  return {
    op: layer.op,
    input: value,
    mean,
    variance,
    neighbours: [],
    scale,
    shift,
    output: activateValue(normalized * scale + shift, layer.activation),
  };
}

/** The largest terms by size, and what the rest add up to. */
export function topTerms(
  terms: Term[],
  count: number,
): { shown: Term[]; rest: number; restCount: number } {
  const order = terms.slice().sort((a, b) => Math.abs(b.product) - Math.abs(a.product));
  const shown = order.slice(0, count);
  const rest = order.slice(count).reduce((sum, term) => sum + term.product, 0);
  return { shown, rest, restCount: Math.max(0, terms.length - count) };
}

/** Probabilities from a softmax, back to the logits' differences from the largest. */
export function softmaxRows(
  probabilities: Float32Array,
  labels: readonly string[] | null,
  count: number,
) {
  const order = Array.from(probabilities.keys()).sort(
    (a, b) => probabilities[b]! - probabilities[a]!,
  );
  const top = probabilities[order[0]!]!;
  return order.slice(0, count).map((index) => ({
    index,
    label: labels?.[index] ?? `Class ${index + 1}`,
    probability: probabilities[index]!,
    // e^(z - z_max) = p / p_max, so z - z_max = ln(p / p_max).
    offset: Math.log(probabilities[index]! / top),
  }));
}
