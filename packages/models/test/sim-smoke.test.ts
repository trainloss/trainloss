import { describe, expect, it } from 'vitest';
import {
  analyzeNetwork,
  NETWORK_LANDMARKS,
  networkParameters,
  NetworkWeights,
  planPass,
  runNetwork,
  tensor,
  type PassInput,
} from '../src';

// VGG-16 and ResNet-50 take seconds each; the generated-code fixtures cover their layers.
const QUICK = [
  'mark-i-perceptron',
  'nettalk',
  'lenet-1989',
  'lenet-5',
  'alexnet',
  'seq2seq',
  'transformer',
];

describe('landmark passes', () => {
  it.each(QUICK)('runs %s to finite outputs, one step per planned step', (id) => {
    const model = NETWORK_LANDMARKS.find((entry) => entry.id === id)!;
    const analysis = analyzeNetwork(model.network);
    const weights = new NetworkWeights(networkParameters(model.network, analysis));
    const first = model.network.layers[0]!;
    let input: PassInput;
    if (first.kind === 'input') {
      const values = tensor(first.shape.slice());
      for (let i = 0; i < values.data.length; i += 1) values.data[i] = Math.sin(i * 0.37);
      input = { kind: 'tensor', tensor: values };
    } else {
      input = {
        kind: 'tokens',
        sequences: [
          { ids: [5, 6, 7, 8, 9], labels: ['a', 'b', 'c', 'd', 'e'] },
          { ids: [1, 10, 11, 12], labels: ['<s>', 'f', 'g', 'h'] },
        ],
      };
    }
    const steps = runNetwork(model.network, weights, input, {}, analysis);
    expect(steps.map((step) => step.id)).toEqual(planPass(model.network).map((step) => step.id));
    for (const step of steps) {
      expect(
        step.output.data.every((value) => Number.isFinite(value)),
        step.id,
      ).toBe(true);
    }
  });
});
