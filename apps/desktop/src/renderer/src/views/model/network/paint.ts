import type { NetworkWeights, PassStep } from '@trainloss/models';
import type { MapImage } from '@trainloss/viz';
import { absMax } from './colors';

/** What to draw on one layer or part of the 3D view: maps on its panels, or unit values. */
export interface NetworkPaint {
  /** Changes whenever the content does, so unchanged layers are not drawn again. */
  key: string;
  layer: number;
  part: number | null;
  maps?: MapImage[];
  units?: { values: Float32Array; scale: number };
}

/** A layer draws at most this many panels; more maps than that are sampled evenly. */
const MAX_PANELS = 16;
const TINTS = ['red', 'green', 'blue'] as const;
/**
 * Larger tensors are left undrawn: untrained values are made when first read, and a
 * fully connected layer of a large image network holds tens of millions of them.
 */
const MAX_VALUES = 4_000_000;

function sampled(count: number): number[] {
  if (count <= MAX_PANELS) return Array.from({ length: count }, (_, index) => index);
  return Array.from({ length: MAX_PANELS }, (_, index) =>
    Math.round((index * (count - 1)) / (MAX_PANELS - 1)),
  );
}

/** A step's output, drawn where the step's layer is: its maps, or its units' values. */
export function stepPaint(step: PassStep, run: string): NetworkPaint {
  const { output } = step;
  const key = `${run}:${step.id}`;
  if (output.shape.length === 3 && !step.sequence) {
    const [channels, height, width] = output.shape as [number, number, number];
    const scale = absMax(output.data) || 1;
    // A color picture shows each channel in its own color.
    const color = step.layer === 0 && channels === 3;
    const maps = sampled(channels).map((channel): MapImage => ({
      width,
      height,
      values: output.data.subarray(channel * width * height, (channel + 1) * width * height),
      scale,
      index: channel,
      ...(color ? { tint: TINTS[channel] } : {}),
    }));
    return { key, layer: step.layer, part: step.part, maps };
  }
  // Sequences show their last position, where the output is read.
  let values = output.data;
  if (output.shape.length === 2) {
    const [rows, columns] = output.shape as [number, number];
    values = output.data.subarray((rows - 1) * columns, rows * columns);
  }
  return {
    key,
    layer: step.layer,
    part: step.part,
    units: { values, scale: absMax(values) || 1 },
  };
}

/**
 * Each layer's weights drawn on it: a convolution's filters on its maps, averaged over
 * the maps they read, and a dense layer's units by the size of their incoming weights.
 */
export function weightPaint(weights: NetworkWeights, version: string): NetworkPaint[] {
  const paints: NetworkPaint[] = [];
  const seen = new Set<string>();
  for (const tensor of weights.parameters) {
    if (!tensor.trainable) continue;
    if (tensor.shape.reduce((total, size) => total * size, 1) > MAX_VALUES) continue;
    const slot = `${tensor.layer}:${tensor.part ?? ''}`;
    if (seen.has(slot)) continue;
    const key = `${version}:${tensor.key}`;
    if (tensor.shape.length === 4) {
      const [out, inputs, height, width] = tensor.shape as [number, number, number, number];
      const values = weights.values(tensor.key);
      const area = height * width;
      const scale = absMax(values) || 1;
      const maps = sampled(out).map((channel): MapImage => {
        const mean = new Float32Array(area);
        for (let input = 0; input < inputs; input += 1) {
          const offset = (channel * inputs + input) * area;
          for (let at = 0; at < area; at += 1) mean[at]! += values[offset + at]! / inputs;
        }
        return { width, height, values: mean, scale };
      });
      paints.push({ key, layer: tensor.layer, part: tensor.part, maps });
      seen.add(slot);
    } else if (tensor.shape.length === 2 && tensor.shape[0]! > 1) {
      const [out, inputs] = tensor.shape as [number, number];
      const values = weights.values(tensor.key);
      const norms = new Float32Array(out);
      for (let unit = 0; unit < out; unit += 1) {
        let squares = 0;
        for (let input = 0; input < inputs; input += 1) {
          const value = values[unit * inputs + input]!;
          squares += value * value;
        }
        norms[unit] = Math.sqrt(squares);
      }
      paints.push({
        key,
        layer: tensor.layer,
        part: tensor.part,
        units: { values: norms, scale: absMax(norms) || 1 },
      });
      seen.add(slot);
    }
  }
  return paints;
}
