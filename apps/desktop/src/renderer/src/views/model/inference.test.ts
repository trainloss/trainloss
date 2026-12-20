import { describe, expect, it } from 'vitest';
import {
  headLevels,
  layerLevels,
  lensAt,
  lensNotes,
  niceMax,
  percent,
  type InferenceTrace,
} from './inference';

// Two layers, two heads, three tokens. State-major arrays: state * tokens + position.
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

describe('lensAt', () => {
  it('reads every state at one position', () => {
    const rows = lensAt(trace, 2);
    expect(rows.map((row) => row.state)).toEqual([0, 1, 2]);
    expect(rows.map((row) => row.text)).toEqual([' a', ' down', ' down']);
    expect(rows.map((row) => row.norm)).toEqual([3, 6, 9]);
    expect(rows[2]!.prob).toBeCloseTo(0.7);
  });

  it('leaves predictions empty without a lens', () => {
    const rows = lensAt({ ...trace, lens: null }, 0);
    expect(rows.every((row) => row.id === null && row.prob === null)).toBe(true);
    expect(lensNotes(rows, (text) => text)).toBeNull();
  });
});

describe('lensNotes', () => {
  it('writes each change with its probability and carries it on while it holds', () => {
    expect(lensNotes(lensAt(trace, 1), (text) => text.trim())).toEqual([
      { from: 0, to: 0, text: 'a 10%' },
      { from: 1, to: 2, text: 'on 20%' },
    ]);
    expect(lensNotes(lensAt(trace, 2), (text) => text.trim())).toEqual([
      { from: 0, to: 0, text: 'a 10%' },
      { from: 1, to: 2, text: 'down 20%' },
    ]);
  });
});

describe('levels', () => {
  it('splits head values by layer', () => {
    const levels = headLevels(trace, 'spread');
    expect([...levels.get(1)!]).toEqual([expect.closeTo(0.3), expect.closeTo(0.4)]);
  });

  it('scales layer updates at a position to the largest', () => {
    expect([...layerLevels(trace, 2)]).toEqual([0.5, 1]);
  });
});

describe('percent', () => {
  it('formats probabilities', () => {
    expect(percent(0.262)).toBe('26%');
    expect(percent(0.0943)).toBe('9.4%');
    expect(percent(0.0004)).toBe('<0.1%');
    expect(percent(0.999)).toBe('100%');
  });
});

describe('niceMax', () => {
  it('rounds up to 1, 2 or 5 times a power of ten', () => {
    expect(niceMax(822)).toBe(1000);
    expect(niceMax(116.8)).toBe(200);
    expect(niceMax(4.2)).toBe(5);
    expect(niceMax(5)).toBe(5);
    expect(niceMax(0)).toBe(1);
  });
});
