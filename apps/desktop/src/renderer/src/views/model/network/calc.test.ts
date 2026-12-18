import {
  analyzeNetwork,
  NETWORK_LANDMARKS,
  networkParameters,
  NetworkWeights,
  runNetwork,
  tensor,
  type PassStep,
} from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import { convUnit, denseUnit, normUnit, poolUnit } from './calc';
import { formatUnits, parseUnits } from './EditView';

function pass(id: string) {
  const model = NETWORK_LANDMARKS.find((entry) => entry.id === id)!;
  const spec = model.network;
  const analysis = analyzeNetwork(spec);
  const weights = new NetworkWeights(networkParameters(spec, analysis));
  const first = spec.layers[0]!;
  if (first.kind !== 'input') throw new Error('Needs an image input');
  const input = tensor(first.shape.slice());
  for (let i = 0; i < input.data.length; i += 1) input.data[i] = Math.sin(i * 0.11);
  const steps = runNetwork(spec, weights, { kind: 'tensor', tensor: input }, {}, analysis);
  return { spec, weights, steps };
}

function close(a: number, b: number) {
  expect(Math.abs(a - b)).toBeLessThanOrEqual(1e-4 * Math.max(1, Math.abs(b)));
}

function at(step: PassStep, channel: number, y: number, x: number) {
  const [, height, width] = step.output.shape as [number, number, number];
  return step.output.data[(channel * height + y) * width + x]!;
}

describe('step calculations', () => {
  const lenet = pass('lenet-5');

  it('rebuilds convolution units, including partly connected ones', () => {
    for (const name of ['C1', 'C3', 'C5']) {
      const step = lenet.steps.find((entry) => entry.title.startsWith(name) || entry.id === name)!;
      const [filters, height, width] = step.output.shape as [number, number, number];
      for (const [f, y, x] of [
        [0, 0, 0],
        [filters - 1, height - 1, width - 1],
        [Math.floor(filters / 2), Math.floor(height / 2), Math.floor(width / 3)],
      ] as const) {
        close(convUnit(lenet.spec, step, lenet.weights, f, y, x).output, at(step, f, y, x));
      }
    }
  });

  it('rebuilds subsampling and dense units', () => {
    const s2 = lenet.steps.find((entry) => entry.id === 'S2')!;
    close(poolUnit(lenet.spec, s2, lenet.weights, 3, 5, 7).output, at(s2, 3, 5, 7));
    const f6 = lenet.steps.find((entry) => entry.id === 'F6')!;
    close(denseUnit(lenet.spec, f6, lenet.weights, 17).output, f6.output.data[17]!);
    const output = lenet.steps.at(-1)!;
    close(denseUnit(lenet.spec, output, lenet.weights, 4).output, output.output.data[4]!);
  });

  it('rebuilds local response normalization and max pooling', () => {
    const alexnet = pass('alexnet');
    const norm = alexnet.steps.find((entry) => alexnet.spec.layers[entry.layer]!.kind === 'norm')!;
    const [, , width] = norm.output.shape as [number, number, number];
    close(
      normUnit(alexnet.spec, norm, alexnet.weights, 10, 4 * width + 9).output,
      at(norm, 10, 4, 9),
    );
    const pool = alexnet.steps.find((entry) => alexnet.spec.layers[entry.layer]!.kind === 'pool')!;
    close(poolUnit(alexnet.spec, pool, alexnet.weights, 2, 6, 3).output, at(pool, 2, 6, 3));
  });
});

describe('unit lists', () => {
  it('reads and writes ranges counted from 1', () => {
    expect(parseUnits('1, 3-5, 9, 40', 10)).toEqual([0, 2, 3, 4, 8]);
    expect(formatUnits([0, 2, 3, 4, 8])).toBe('1, 3-5, 9');
  });
});
