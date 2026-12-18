import { describe, expect, it } from 'vitest';
import {
  analyzeNetwork,
  fitTrained,
  fitTrainedTensors,
  NETWORK_LANDMARKS,
  networkParameters,
  NetworkWeights,
  runNetwork,
  tensor,
  type NetworkSpec,
} from '../src';

function outputOf(spec: NetworkSpec, weights: NetworkWeights): Float32Array {
  const first = spec.layers[0]!;
  if (first.kind !== 'input') throw new Error('Needs an input layer');
  const input = tensor(first.shape.slice());
  for (let i = 0; i < input.data.length; i += 1) input.data[i] = i % 7 === 0 ? 1 : 0;
  const steps = runNetwork(
    spec,
    weights,
    { kind: 'tensor', tensor: input },
    {},
    analyzeNetwork(spec),
  );
  return steps[steps.length - 1]!.output.data;
}

describe('fitTrained', () => {
  it('copies units along the first axis and zeroes new inputs along the second', () => {
    // Two units reading two inputs, widened to three units reading three inputs.
    const fitted = fitTrained({ shape: [2, 2], values: new Float32Array([1, 2, 3, 4]) }, [3, 3]);
    expect(Array.from(fitted!)).toEqual([1, 2, 0, 3, 4, 0, 1, 2, 0]);
  });

  it('drops removed units and inputs', () => {
    const fitted = fitTrained(
      { shape: [3, 2], values: new Float32Array([1, 2, 3, 4, 5, 6]) },
      [2, 1],
    );
    expect(Array.from(fitted!)).toEqual([1, 3]);
  });

  it('gives up when the number of axes changed', () => {
    expect(fitTrained({ shape: [4], values: new Float32Array(4) }, [2, 2])).toBeNull();
  });
});

describe('fitTrainedTensors', () => {
  it('keeps a widened network’s output as trained', () => {
    const spec = NETWORK_LANDMARKS.find((entry) => entry.id === 'nettalk')!.network;
    const parameters = networkParameters(spec, analyzeNetwork(spec));
    const original = new NetworkWeights(parameters);
    // Stand-in trained values: the deterministic ones, with their shapes.
    const trained = new Map(
      parameters.map((entry) => [
        entry.key,
        { shape: entry.shape, values: original.values(entry.key) },
      ]),
    );
    const before = outputOf(spec, original);

    const hidden = spec.layers.findIndex((layer) => layer.kind === 'dense');
    const widened: NetworkSpec = {
      ...spec,
      layers: spec.layers.map((layer, index) =>
        index === hidden && layer.kind === 'dense' ? { ...layer, units: layer.units + 12 } : layer,
      ),
    };
    const edited = networkParameters(widened, analyzeNetwork(widened));
    const { tensors, carried } = fitTrainedTensors(trained, edited);
    expect(carried.size).toBeGreaterThan(0);
    const weights = new NetworkWeights(edited, tensors, null, carried);
    expect(weights.origin([...carried][0]!)).toBe('carried');

    const after = outputOf(widened, weights);
    expect(after.length).toBe(before.length);
    for (let i = 0; i < before.length; i += 1) expect(after[i]).toBeCloseTo(before[i]!, 5);
  });
});
