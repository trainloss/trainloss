import { describe, expect, it } from 'vitest';
import type { InferenceTrace } from '../inference';
import { embedCalc, layerCalc, outputCalc, tokenCalc, type CalcSpec } from './step-calc';

// Two layers, three tokens, two sampled numbers per vector, so the arithmetic can be
// checked by hand. Arrays run state (or layer) by position by dimension.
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
    spread: new Float32Array(4),
    previous: new Float32Array(4),
    first: new Float32Array(4),
  },
  lens: {
    ids: [20, 20, 20, 21, 21, 22, 21, 21, 22],
    probs: new Float32Array([0.1, 0.1, 0.1, 0.2, 0.2, 0.2, 0.5, 0.6, 0.7]),
    last: [],
  },
  next: [
    { id: 22, prob: 0.7, logit: 5 },
    { id: 21, prob: 0.2, logit: 3.75 },
  ],
  texts: new Map([
    [20, ' a'],
    [21, ' on'],
    [22, ' down'],
  ]),
  elapsedMs: 5,
  untrained: false,
  adapted: null,
  hiddenSize: 64,
  sampleDims: 2,
  // h0, h1, h2 for each of the three tokens.
  residualSample: new Float32Array([
    0.5, 1, 0.25, 0.5, 0, 0, 1, 1.5, 0.5, 0.75, 0, 0, 2, 2, 1, 1, 0, 0,
  ]),
  embeddingSample: new Float32Array([0.25, 0.5, 0.25, 0.5, 0, 0]),
  parts: {
    attentionNorms: new Float32Array([0.5, 0.25, 0, 0.75, 0.5, 0]),
    mlpNorms: new Float32Array([0.5, 0.25, 0, 0.5, 0.25, 0]),
    // Layer 1: attention adds 0.25 and the MLP 0.25 to the first number of token 1.
    attention: new Float32Array([0.25, 0.25, 0.125, 0.125, 0, 0, 0.5, 0.25, 0.25, 0, 0, 0]),
    mlp: new Float32Array([0.25, 0.25, 0.125, 0.125, 0, 0, 0.5, 0.25, 0.25, 0.25, 0, 0]),
  },
};

const spec: CalcSpec = {
  vocabSize: 50,
  hiddenSize: 64,
  position: 'learned',
  normPlacement: 'pre',
  parallelResidual: false,
  heads: 2,
};

const texOf = (lines: { tex: string }[]) => lines.map((line) => line.tex).join('\n');

describe('tokenCalc', () => {
  it('goes from bytes to the ID and the position', () => {
    const tex = texOf(tokenCalc(trace, 1, spec));
    expect(tex).toContain('20\\ 63\\ 61\\ 74');
    expect(tex).toContain('= 11');
    expect(tex).toContain('t = 2');
  });
});

describe('embedCalc', () => {
  it('adds the learned position to the embedding row', () => {
    const tex = texOf(embedCalc(trace, 0, spec));
    expect(tex).toContain('E_{10}');
    // h0 = [0.5, 1] and E = [0.25, 0.5], so P = [0.25, 0.5].
    expect(tex).toContain('P_{1} = \\left[\\,0.25,\\; 0.5,\\; \\dots');
    expect(tex).toContain('\\lVert h_0 \\rVert');
  });

  it('says when the row is the stream as it is', () => {
    const same = { ...trace, embeddingSample: trace.residualSample!.slice(0, 6) };
    const lines = embedCalc(same, 0, { ...spec, position: 'rotary' });
    expect(texOf(lines)).toContain('h_0 = E_{10}');
    expect(lines.some((line) => line.note?.includes('rotations'))).toBe(true);
  });
});

describe('layerCalc', () => {
  it('adds attention and the MLP to the stream, number by number', () => {
    const tex = texOf(layerCalc(trace, 0, 0, spec, null));
    // Token 0 enters layer 1 at 0.5 and leaves at 1 = 0.5 + 0.25 + 0.25.
    expect(tex).toContain('h_{1} = h_{0} + a + m: \\quad 0.5 + 0.25 + 0.25 = 1');
    expect(tex).toContain('\\lVert h_{1} - h_{0} \\rVert = 1');
  });

  it('lists the largest attention shares', () => {
    const shares = [
      { text: 'The', share: 0.6 },
      { text: ' cat', share: 0.3 },
      { text: ' sat', share: 0.1 },
    ];
    const mean = layerCalc(trace, 1, 2, spec, { shares, head: null });
    expect(texOf(mean)).toContain('0.6\\,v_{\\text{“The”}} + 0.3\\,v_{\\text{“·cat”}}');
    expect(texOf(mean)).toContain('\\overline');
    const one = layerCalc(trace, 1, 2, spec, { shares, head: 1 });
    expect(texOf(one)).toContain('p^{(2)}_{t,j}');
  });

  it('falls back to the whole block when the split is unknown', () => {
    const tex = texOf(layerCalc({ ...trace, parts: null }, 0, 0, spec, null));
    expect(tex).toContain('\\operatorname{Block}_{1}');
  });

  it('ends with the lens prediction', () => {
    const tex = texOf(layerCalc(trace, 1, 2, spec, null));
    expect(tex).toContain('\\text{“·down”}');
    expect(tex).toContain('70\\%');
  });
});

describe('outputCalc', () => {
  it('turns scores into a probability', () => {
    const tex = texOf(outputCalc(trace, 0, spec));
    expect(tex).toContain('z_{\\text{“·down”}} = 5');
    // log-sum-exp = 5 − ln 0.7 ≈ 5.357.
    expect(tex).toContain('\\log \\textstyle\\sum_j e^{z_j} = 5.357');
    expect(tex).toContain('= 70\\%');
  });

  it('works without logits', () => {
    const plain = { ...trace, next: [{ id: 22, prob: 0.7 }] };
    expect(texOf(outputCalc(plain, 0, spec))).toContain('\\operatorname{softmax}(z)');
  });
});
