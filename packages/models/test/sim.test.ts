import { describe, expect, it } from 'vitest';
import {
  analyzeNetwork,
  centerDigit,
  crc32,
  demoFor,
  digitTensor,
  drawStrokes,
  DIGIT_STROKES,
  isPerceptron,
  letterWindow,
  NETWORK_LANDMARKS,
  networkParameters,
  NetworkWeights,
  planPass,
  renderScene,
  runNetwork,
  sentenceInput,
  trainPerceptron,
  wordIds,
} from '../src';

const network = (id: string) => NETWORK_LANDMARKS.find((model) => model.id === id)!.network;

describe('inputs', () => {
  it('hashes words the way Python’s zlib.crc32 does', () => {
    expect(crc32('hello')).toBe(907060870);
    expect(wordIds('Hello, world!', 1000)).toEqual({
      ids: [
        4 + (907060870 % 996),
        4 + (crc32(',') % 996),
        4 + (crc32('world') % 996),
        4 + (crc32('!') % 996),
      ],
      labels: ['hello', ',', 'world', '!'],
    });
  });

  it('centers a drawn digit in 28 × 28 with its ink in a 20 × 20 box', () => {
    const image = centerDigit(drawStrokes(DIGIT_STROKES[7]!), 112);
    let ink = 0;
    let cx = 0;
    let cy = 0;
    let top = 28;
    let bottom = -1;
    image.forEach((value, index) => {
      ink += value;
      cx += ((index % 28) + 0.5) * value;
      cy += (Math.floor(index / 28) + 0.5) * value;
      if (value > 0.05) {
        top = Math.min(top, Math.floor(index / 28));
        bottom = Math.max(bottom, Math.floor(index / 28));
      }
    });
    expect(cx / ink).toBeCloseTo(14, 0);
    expect(cy / ink).toBeCloseTo(14, 0);
    expect(bottom - top + 1).toBeGreaterThanOrEqual(19);
    expect(bottom - top + 1).toBeLessThanOrEqual(22);
  });

  it('fits digits to LeNet-5 and the 1989 network', () => {
    const image = drawStrokes(DIGIT_STROKES[3]!);
    const five = digitTensor(image, 112, [1, 32, 32], -0.1, 1.175);
    expect(five.data.length).toBe(1024);
    expect(Math.min(...five.data)).toBeCloseTo(-0.1, 5);
    expect(Math.max(...five.data)).toBeLessThanOrEqual(1.175 + 1e-6);
    expect(digitTensor(image, 112, [1, 16, 16], -1, 1).data.length).toBe(256);
  });

  it('codes NETtalk windows one-hot, padded with word boundaries', () => {
    const { values, letters } = letterWindow('cat', 0);
    expect(letters).toEqual([' ', ' ', ' ', 'c', 'a', 't', ' ']);
    expect(values.reduce((sum, value) => sum + value, 0)).toBe(7);
  });

  it('renders every scene within 0 to 1', () => {
    for (const scene of ['sunset', 'shapes', 'stripes', 'checkerboard', 'face'] as const) {
      const rgb = renderScene(scene, 32);
      expect(rgb.length).toBe(3 * 32 * 32);
      expect(Math.min(...rgb)).toBeGreaterThanOrEqual(0);
      expect(Math.max(...rgb)).toBeLessThanOrEqual(1);
    }
  });

  it('makes source and target tokens for translation models, reversing the source for seq2seq', () => {
    const input = sentenceInput(network('seq2seq'), 'the cat sleeps .', 'le chat dort .', true);
    expect(input.kind).toBe('tokens');
    if (input.kind !== 'tokens') return;
    expect(input.sequences[0]!.labels).toEqual(['.', 'sleeps', 'cat', 'the']);
    expect(input.sequences[1]!.labels).toEqual(['<s>', 'le', 'chat', 'dort', '.']);
  });
});

describe('perceptron', () => {
  it('learns the letters with the perceptron rule', () => {
    const spec = network('mark-i-perceptron');
    expect(isPerceptron(spec)).toBe(true);
    const result = trainPerceptron(spec);
    expect(result.accuracy).toBeGreaterThan(0.6);
    expect(result.trained.get('response_units.weight')!.length).toBe(8 * 512);
  });
});

describe('pass', () => {
  it('plans one step per layer, block and stacked layer', () => {
    expect(
      planPass(network('resnet-50'))
        .map((step) => step.id)
        .slice(0, 6),
    ).toEqual(['Image', 'conv1', 'bn1', 'pool1', 'conv2_x#1', 'conv2_x#2']);
    expect(planPass(network('transformer')).length).toBe(1 + 6 + 1 + 6 + 1);
  });

  it('refuses to skip a layer that changes the shape', () => {
    const spec = network('lenet-5');
    const weights = new NetworkWeights(networkParameters(spec));
    const input = digitTensor(drawStrokes(DIGIT_STROKES[1]!), 112, [1, 32, 32], -0.1, 1.175);
    expect(() =>
      runNetwork(
        spec,
        weights,
        { kind: 'tensor', tensor: input },
        { ablations: { skipped: ['C3'], silenced: {} } },
      ),
    ).toThrow('C3 cannot be skipped');
  });

  it('chooses a demo from the shape of networks it does not know', () => {
    const spec = {
      layers: [
        { kind: 'input' as const, name: 'x', shape: [3, 32, 32], description: '' },
        { kind: 'conv' as const, name: 'conv', filters: 4, kernel: 3 },
      ],
    };
    analyzeNetwork(spec);
    expect(demoFor(null, spec).input.kind).toBe('image');
    expect(demoFor('lenet-5', network('lenet-5')).weights).toBe('lenet-5.safetensors');
  });
});

import {
  describeChanges,
  insertLayer,
  patchLayer,
  removeLayer,
  restoreConnections,
  sameLayer,
} from '../src';

describe('edits', () => {
  it('describes changed, added and removed layers', () => {
    const lenet = network('lenet-5');
    let edited = patchLayer(lenet, 1, { filters: 8 });
    edited = patchLayer(edited, 3, { filters: 12 });
    edited = insertLayer(edited, 6, 'dense', null);
    edited = removeLayer(edited, 2);
    const changes = describeChanges(lenet, edited);
    expect(changes).toContain('Removed S2 (pooling layer)');
    expect(changes).toContain('C1: filters 8 instead of 6');
    expect(changes).toContain('C3 reads every input map instead of the paper’s connection table');
    expect(changes).toContain('Added fc_new (fully connected layer) after F6');
    expect(() => analyzeNetwork(edited)).not.toThrow();
  });

  it('drops what is written about a layer once the layer is another one', () => {
    const lenet = network('lenet-5');
    const s2 = lenet.layers[2]!;
    expect(s2.note).toContain('2 × 2 window');
    const edited = patchLayer(lenet, 2, { size: 3 });
    expect(edited.layers[2]!.note).toBeUndefined();
    expect(edited.layers[3]!.note).toBe(lenet.layers[3]!.note);
    // Setting it back makes it the published layer again.
    expect(sameLayer(edited.layers[2]!, s2)).toBe(false);
    expect(sameLayer(patchLayer(edited, 2, { size: 2 }).layers[2]!, s2)).toBe(true);
  });

  it('puts connections back with the filter count they were made for', () => {
    const lenet = network('lenet-5');
    const c3 = lenet.layers[3]!;
    // Typing 16 passes through 1.
    const typed = patchLayer(patchLayer(lenet, 3, { filters: 1 }), 3, { filters: 16 });
    expect(sameLayer(typed.layers[3]!, c3)).toBe(false);
    expect(sameLayer(restoreConnections(typed, 3, lenet).layers[3]!, c3)).toBe(true);
    // They read six maps, so they no longer fit after a layer with four.
    const fewer = patchLayer(typed, 1, { filters: 4 });
    expect(restoreConnections(fewer, 3, lenet)).toBe(fewer);
    const more = patchLayer(lenet, 3, { filters: 20 });
    expect(restoreConnections(more, 3, lenet)).toBe(more);
  });

  it('keeps shared tables the same size', () => {
    const edited = patchLayer(network('transformer'), 0, { width: 256 });
    const analysis = analyzeNetwork(edited);
    expect(analysis.layers[2]!.output).toEqual([256]);
    expect(analysis.layers[4]!.output).toEqual([37_000]);
  });
});
