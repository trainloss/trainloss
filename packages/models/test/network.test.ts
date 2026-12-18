import { describe, expect, it } from 'vitest';
import {
  analyzeNetwork,
  formatShape,
  NETWORK_LANDMARKS,
  networkLandmarkFor,
  networkSource,
} from '../src';

function landmark(id: string) {
  const model = NETWORK_LANDMARKS.find((entry) => entry.id === id);
  if (!model) throw new Error(`No landmark ${id}`);
  return analyzeNetwork(model.network);
}

describe('analyzeNetwork', () => {
  it('matches the counts LeCun et al. give for the 1989 LeNet', () => {
    const analysis = landmark('lenet-1989');
    expect(analysis.total).toBe(9_760);
    expect(analysis.connections).toBe(64_660);
    const units = analysis.layers.reduce(
      (sum, entry) => sum + entry.output.reduce((total, size) => total * size, 1),
      0,
    );
    expect(units).toBe(1_256);
    expect(analysis.layers.map((entry) => formatShape(entry.output))).toEqual([
      '1 × 16 × 16',
      '12 × 8 × 8',
      '12 × 4 × 4',
      '30',
      '10',
    ]);
  });

  it('matches the per-layer counts of LeNet-5', () => {
    const analysis = landmark('lenet-5');
    expect(analysis.layers.slice(1).map((entry) => entry.parameters)).toEqual([
      156, 12, 1_516, 32, 48_120, 10_164, 840,
    ]);
    expect(analysis.layers.slice(1).map((entry) => entry.connections)).toEqual([
      122_304, 5_880, 151_600, 2_000, 48_120, 10_164, 840,
    ]);
    expect(analysis.total).toBe(60_840);
    expect(formatShape(analysis.layers[5]!.output)).toBe('120 × 1 × 1');
  });

  it('counts AlexNet with its two-GPU grouping', () => {
    const analysis = landmark('alexnet');
    const sizes = analysis.layers
      .filter((entry) => entry.layer.kind === 'pool')
      .map((entry) => entry.output[1]);
    expect(sizes).toEqual([27, 13, 6]);
    expect(analysis.layers[1]!.output).toEqual([96, 55, 55]);
    expect(analysis.total).toBe(60_965_224);
  });

  it('counts VGG-16 and ResNet-50 the way torchvision does', () => {
    expect(landmark('vgg-16').total).toBe(138_357_544);
    const resnet = landmark('resnet-50');
    expect(resnet.total).toBe(25_557_032);
    expect(resnet.layers.find((entry) => entry.layer.name === 'conv5_x')!.output).toEqual([
      2048, 7, 7,
    ]);
  });

  it('counts the sequence models', () => {
    // 384M in the paper: 240M of embeddings, 64M of LSTM and an 80M softmax.
    const seq2seq = landmark('seq2seq');
    expect(seq2seq.total).toBe(384_112_000);
    expect(seq2seq.components.recurrent).toBe(64_032_000);
    const transformer = landmark('transformer');
    expect(transformer.components.embedding).toBe(37_000 * 512);
    expect(transformer.total).toBe(63_082_496);
    expect(landmark('mark-i-perceptron').total).toBe(4_096);
    expect(landmark('mark-i-perceptron').connections).toBeNull();
    expect(landmark('nettalk').total).toBe(18_426);
  });

  it('reads every landmark and gives each a source', () => {
    const years = NETWORK_LANDMARKS.map((model) => model.released);
    expect(years).toEqual([...years].sort((a, b) => a - b));
    for (const model of NETWORK_LANDMARKS) {
      expect(() => analyzeNetwork(model.network), model.id).not.toThrow();
      expect(networkLandmarkFor(networkSource(model.id))).toBe(model);
    }
    expect(networkLandmarkFor('hf:openai-community/gpt2')).toBeUndefined();
  });

  it('rejects layers that do not fit together', () => {
    expect(() =>
      analyzeNetwork({
        layers: [
          { kind: 'input', name: 'In', shape: [10], description: '' },
          { kind: 'conv', name: 'Conv', filters: 2, kernel: 3 },
        ],
      }),
    ).toThrow('Conv needs feature maps as input');
  });
});
