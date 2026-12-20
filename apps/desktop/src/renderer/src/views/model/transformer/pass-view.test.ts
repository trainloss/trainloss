import { describe, expect, it } from 'vitest';
import type { InferenceTrace } from '../inference';
import { passView, stepProgress } from './pass-view';

// Two layers, two heads, three tokens, as in inference.test.ts.
const trace: InferenceTrace = {
  id: 1,
  device: 'cpu',
  dtype: 'float32',
  tokens: [
    { id: 10, text: 'The' },
    { id: 11, text: ' cat' },
    { id: 12, text: ' sat' },
  ],
  truncated: false,
  layerCount: 2,
  headCount: 2,
  residualNorms: new Float32Array([1, 2, 3, 4, 5, 6, 7, 8, 9]),
  updateNorms: new Float32Array([1, 1, 2, 3, 3, 4]),
  heads: {
    spread: new Float32Array([0.1, 0.2, 0.3, 0.4]),
    previous: new Float32Array(4),
    first: new Float32Array(4),
  },
  lens: {
    ids: [20, 20, 20, 21, 21, 22, 21, 21, 22],
    probs: new Float32Array([0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.5, 0.6, 0.7]),
    last: [],
  },
  next: [{ id: 22, prob: 0.7 }],
  texts: new Map([
    [20, ' a'],
    [21, ' on'],
    [22, ' down'],
  ]),
  elapsedMs: 5,
  cached: false,
  untrained: false,
  adapted: null,
  hiddenSize: 64,
  sampleDims: 0,
  residualSample: null,
  embeddingSample: null,
  parts: null,
};

describe('stepProgress', () => {
  it('places each step along the model', () => {
    expect(stepProgress({ kind: 'tokens' }, 2)).toBe(-2);
    expect(stepProgress({ kind: 'embed' }, 2)).toBe(-1);
    expect(stepProgress({ kind: 'layer', layer: 1 }, 2)).toBe(1);
    expect(stepProgress({ kind: 'output' }, 2)).toBe(2);
    expect(stepProgress(undefined, 2)).toBeNull();
  });
});

describe('passView', () => {
  it('shows nothing before a run', () => {
    expect(passView(null, undefined)).toEqual({ progress: null, view: null });
  });

  it('shows heads, layers and predictions only as far as the pass has come', () => {
    const { progress, view } = passView(trace, { kind: 'layer', layer: 0 });
    expect(progress).toBe(0);
    expect([...view!.headLevels.keys()]).toEqual([0]);
    expect(view!.layerLevels[1]).toBe(0);
    // The embedding's prediction and the one after layer 1; not yet the one after layer 2.
    expect(view!.notes?.map(({ from, to }) => [from, to])).toEqual([
      [0, 0],
      [1, 1],
    ]);
  });

  it('shows everything at the output', () => {
    const { view } = passView(trace, { kind: 'output' });
    expect([...view!.headLevels.keys()]).toEqual([0, 1]);
    expect(view!.notes?.map(({ from, to }) => [from, to])).toEqual([
      [0, 0],
      [1, 2],
    ]);
  });

  it('dims the whole model at the tokens', () => {
    const { progress, view } = passView(trace, { kind: 'tokens' });
    expect(progress).toBe(-2);
    expect(view!.headLevels.size).toBe(0);
    expect(view!.notes).toEqual([]);
  });
});
