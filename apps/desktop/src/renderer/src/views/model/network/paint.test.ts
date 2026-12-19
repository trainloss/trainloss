import {
  analyzeNetwork,
  NETWORK_LANDMARKS,
  networkParameters,
  NetworkWeights,
  type PassStep,
} from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import { stepPaint, weightPaint } from './paint';

function step(shape: number[], layer = 2, data?: Float32Array): PassStep {
  const size = shape.reduce((total, value) => total * value, 1);
  return {
    id: `layer${layer}`,
    layer,
    part: null,
    parts: null,
    title: 'Layer',
    input: null,
    output: { shape, data: data ?? Float32Array.from({ length: size }, (_, i) => i - size / 2) },
    sequence: shape.length === 2,
    tokens: null,
    skipped: false,
    silenced: [],
    attention: [],
    gates: null,
    inner: [],
    stages: {},
  };
}

describe('stepPaint', () => {
  it('draws each map of a few, on one shared scale', () => {
    const paint = stepPaint(step([6, 4, 4]), 'run');
    expect(paint.maps).toHaveLength(6);
    expect(paint.maps![0]!.values).toHaveLength(16);
    expect(paint.maps![0]!.scale).toBe(48);
    expect(paint.key).toBe('run:layer2');
  });

  it('samples many maps down to the panels a layer draws', () => {
    const paint = stepPaint(step([96, 2, 2]), 'run');
    expect(paint.maps).toHaveLength(16);
    expect(paint.maps![15]!.values[0]).toBe(step([96, 2, 2]).output.data[95 * 4]);
  });

  it('shows a color picture in its three colors', () => {
    const paint = stepPaint(step([3, 2, 2], 0), 'run');
    expect(paint.maps!.map((map) => map.tint)).toEqual(['red', 'green', 'blue']);
  });

  it('colors units, and a sequence by its last position', () => {
    expect(stepPaint(step([10]), 'run').units!.values).toHaveLength(10);
    const sequence = stepPaint(
      step([3, 4], 2, Float32Array.from([0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4])),
      'run',
    );
    expect([...sequence.units!.values]).toEqual([1, 2, 3, 4]);
    expect(sequence.units!.scale).toBe(4);
  });
});

describe('weightPaint', () => {
  it('draws filters on convolutions and weight sizes on dense units', () => {
    const spec = NETWORK_LANDMARKS.find((model) => model.id === 'lenet-5')!.network;
    const weights = new NetworkWeights(networkParameters(spec, analyzeNetwork(spec)), new Map());
    const paints = weightPaint(weights, 'v1');
    const conv = paints.find((paint) => paint.maps);
    expect(conv?.maps?.[0]?.width).toBe(5);
    expect(conv?.maps?.[0]?.values).toHaveLength(25);
    const dense = paints.find((paint) => paint.units);
    expect(dense?.units?.values.every((value) => value >= 0)).toBe(true);
    // One paint per layer or part.
    const slots = paints.map((paint) => `${paint.layer}:${paint.part}`);
    expect(new Set(slots).size).toBe(slots.length);
  });
});
