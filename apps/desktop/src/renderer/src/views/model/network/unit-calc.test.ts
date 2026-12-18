import {
  analyzeNetwork,
  NETWORK_LANDMARKS,
  networkParameters,
  NetworkWeights,
  runNetwork,
  sentenceInput,
  tensor,
  type PassInput,
} from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import { activationLine, unitCalc } from './unit-calc';

function pass(id: string, input?: (spec: ReturnType<typeof specOf>) => PassInput) {
  const spec = specOf(id);
  const analysis = analyzeNetwork(spec);
  const weights = new NetworkWeights(networkParameters(spec, analysis));
  let made: PassInput;
  if (input) made = input(spec);
  else {
    const first = spec.layers[0]!;
    if (first.kind !== 'input') throw new Error('Needs an image input');
    const values = tensor(first.shape.slice());
    for (let i = 0; i < values.data.length; i += 1) values.data[i] = Math.sin(i * 0.11);
    made = { kind: 'tensor', tensor: values };
  }
  const steps = runNetwork(spec, weights, made, {}, analysis);
  return { spec, weights, steps };
}

function specOf(id: string) {
  return NETWORK_LANDMARKS.find((entry) => entry.id === id)!.network;
}

const texOf = (lines: { tex: string }[]) => lines.map((line) => line.tex).join('\n');

describe('unitCalc', () => {
  const lenet = pass('lenet-5');
  const step = (title: string) => lenet.steps.find((entry) => entry.title.startsWith(title))!;

  it('writes out a convolution and ends at the recorded value', () => {
    const c3 = step('C3');
    const calc = unitCalc(lenet.spec, c3, lenet.weights, { channel: 7, y: 4, x: 5 }, null)!;
    expect(calc.title).toBe('Map 8, row 5, column 6');
    const tex = texOf(calc.lines);
    // C3's filters read only some of S2's maps.
    expect(calc.lines[0]!.note).toMatch(/input maps [\d, ]+ of 6/);
    expect(tex).toContain('\\underbrace');
    expect(tex).toContain('z = \\textstyle\\sum + b');
    // The arithmetic matches the pass, so no correction line is added.
    expect(tex).not.toContain('recorded');
  });

  it('writes out subsampling with its coefficient and bias', () => {
    const s2 = step('S2');
    const tex = texOf(
      unitCalc(lenet.spec, s2, lenet.weights, { channel: 3, y: 5, x: 7 }, null)!.lines,
    );
    expect(tex).toContain('z = \\beta s + b');
    expect(tex).not.toContain('recorded');
  });

  it('writes out an RBF distance for the output layer', () => {
    const output = lenet.steps[lenet.steps.length - 1]!;
    const calc = unitCalc(lenet.spec, output, lenet.weights, { channel: 4, y: 0, x: 0 }, null)!;
    expect(texOf(calc.lines)).toContain('(x_i - c_i)^2');
    expect(texOf(calc.lines)).not.toContain('recorded');
  });

  it('says when a step is skipped, and has nothing for the input', () => {
    const c1 = step('C1');
    const skipped = { ...c1, skipped: true };
    expect(
      texOf(unitCalc(lenet.spec, skipped, lenet.weights, { channel: 0, y: 0, x: 0 }, null)!.lines),
    ).toBe('y = x');
    expect(
      unitCalc(lenet.spec, lenet.steps[0]!, lenet.weights, { channel: 0, y: 0, x: 0 }, null),
    ).toBeNull();
  });

  it('writes out local response normalization and max pooling', () => {
    const alexnet = pass('alexnet');
    const norm = alexnet.steps.find((entry) => {
      const layer = alexnet.spec.layers[entry.layer]!;
      return layer.kind === 'norm';
    })!;
    const tex = texOf(
      unitCalc(alexnet.spec, norm, alexnet.weights, { channel: 10, y: 4, x: 9 }, null)!.lines,
    );
    expect(tex).toContain('(k + \\alpha S)^{\\beta}');
    expect(tex).not.toContain('recorded');
    const pool = alexnet.steps.find((entry) => alexnet.spec.layers[entry.layer]!.kind === 'pool')!;
    const max = texOf(
      unitCalc(alexnet.spec, pool, alexnet.weights, { channel: 2, y: 6, x: 3 }, null)!.lines,
    );
    expect(max).toContain('\\max\\{');
    // A 3 × 3 window runs onto a second line, which starts after a comma.
    expect(max).toMatch(/, \\\\ &\\quad/);
    expect(max).not.toContain('recorded');
  });

  it('writes out an LSTM cell and the attention it reads', () => {
    const seq2seq = pass('seq2seq', (spec) => sentenceInput(spec, 'the cat sat', 'le chat', true));
    const lstm = seq2seq.steps.find((entry) => entry.gates?.cell === 'lstm' && entry.input)!;
    const calc = unitCalc(seq2seq.spec, lstm, seq2seq.weights, { channel: 3, y: 1, x: 0 }, null)!;
    const tex = texOf(calc.lines);
    expect(tex).toContain('c_t &= f\\,c_{t-1} + i\\,g');
    expect(tex).toContain('h_t = o \\tanh c_t');
    // h = o · tanh(c) holds for the recorded numbers.
    const units = lstm.gates!.units;
    const perPosition = lstm.gates!.values.length / lstm.output.shape[0]!;
    const o = lstm.gates!.values[perPosition + 3 * units + 3]!;
    const c = lstm.gates!.cells![units + 3]!;
    expect(o * Math.tanh(c)).toBeCloseTo(lstm.output.data[lstm.output.shape[1]! + 3]!, 4);
  });
});

describe('activationLine', () => {
  it('puts the numbers into the formula', () => {
    expect(activationLine('relu', -0.5, 0)!.tex).toBe('y = \\max(0,\\, z) = \\max(0,\\, -0.5) = 0');
    expect(activationLine('threshold', 0.25, 1)!.tex).toContain('= 1');
    expect(activationLine(undefined, 1, 1)).toBeNull();
  });
});
