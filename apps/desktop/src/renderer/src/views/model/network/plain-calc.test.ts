import {
  analyzeNetwork,
  NETWORK_LANDMARKS,
  networkParameters,
  NetworkWeights,
  planPass,
  runNetwork,
  sentenceInput,
  tensor,
  type NetworkSpec,
  type PassInput,
} from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import type { Calc, Line } from '../calc/plain';
import { buildNetScope, netScopeName, type NetContext, type NetScope } from './plain-calc';

function run(spec: NetworkSpec, input?: PassInput, labels: string[] | null = null): NetContext {
  const analysis = analyzeNetwork(spec);
  const weights = new NetworkWeights(networkParameters(spec, analysis));
  let made = input;
  if (!made) {
    const first = spec.layers[0]!;
    if (first.kind !== 'input') throw new Error('Needs an input layer');
    const values = tensor(first.shape.slice());
    for (let i = 0; i < values.data.length; i += 1) values.data[i] = Math.sin(i * 0.11);
    made = { kind: 'tensor', tensor: values };
  }
  const steps = runNetwork(spec, weights, made, {}, analysis);
  return {
    spec,
    weights,
    analysis,
    plan: planPass(spec),
    steps,
    modelStep: 0,
    position: 0,
    labels,
    about: 'a test input',
  };
}

const landmark = (id: string) => NETWORK_LANDMARKS.find((entry) => entry.id === id)!.network;

function lineText(line: Line<NetScope>): string {
  return `${line.lead} ${line.pieces.map((piece) => (typeof piece === 'string' ? piece : piece.text)).join('')}`;
}

function textOf(calc: Calc<NetScope>): string {
  return [
    ...calc.input.map(lineText),
    ...calc.steps.flatMap((step) => [
      step.title,
      step.why,
      step.formula,
      ...step.lines.map(lineText),
    ]),
    ...calc.output.map(lineText),
  ].join('\n');
}

function openers(calc: Calc<NetScope>): NetScope[] {
  const found: NetScope[] = [];
  const lines = [...calc.input, ...calc.steps.flatMap((step) => step.lines), ...calc.output];
  for (const line of lines)
    for (const piece of line.pieces) if (typeof piece !== 'string') found.push(piece.open);
  for (const step of calc.steps) if (step.open) found.push(step.open.target);
  return found;
}

/** A few spread out through a list: the first, the last and some between. */
function spread<T>(items: T[], count: number): T[] {
  if (items.length <= count) return items;
  return Array.from(
    { length: count },
    (_, at) => items[Math.round((at * (items.length - 1)) / (count - 1))]!,
  );
}

/**
 * Builds a part and checks it: every number written out (no "…"), and its arithmetic
 * landing on what the pass recorded. Then opens some of its numbers, `depth` levels down.
 */
function check(context: NetContext, scope: NetScope, depth: number, seen: Set<string>): number {
  const key = JSON.stringify(scope);
  if (seen.has(key)) return 0;
  seen.add(key);
  const built = buildNetScope(scope, context);
  expect(built, `${key} builds`).not.toBeNull();
  const calc = built!.calc;
  expect(calc.steps.length, `${key} has steps`).toBeGreaterThan(0);
  expect(built!.lights).toHaveLength(calc.steps.length);
  const text = textOf(calc);
  expect(text, key).not.toMatch(/…|\.\.\./);
  expect(text, key).not.toMatch(/NaN/);
  expect(text, `${key} matches the pass`).not.toContain('the pass recorded');
  expect(calc.warning ?? null, key).toBeNull();
  expect(netScopeName(scope, context).length).toBeGreaterThan(0);
  let checked = 1;
  if (depth > 0)
    for (const next of spread(openers(calc), 5)) checked += check(context, next, depth - 1, seen);
  return checked;
}

/** Every step of a network at the top, each layer, and numbers opened below them. */
function checkNetwork(context: NetContext, depth = 2) {
  const seen = new Set<string>();
  let checked = 0;
  context.steps.forEach((_, index) => {
    const at = { ...context, modelStep: index };
    const model = buildNetScope({ kind: 'model' }, at)!;
    expect(model.calc.steps).toHaveLength(context.plan.length);
    expect(textOf(model.calc)).not.toMatch(/…|\.\.\./);
    if (index > 0) checked += check(at, { kind: 'layer', step: index }, depth, seen);
  });
  return checked;
}

describe('network calculations', () => {
  it('writes out LeNet-5 from the network down to single products', () => {
    const context = run(landmark('lenet-5'));
    expect(checkNetwork(context)).toBeGreaterThan(40);
  });

  it('writes out a convolution unit in full and traces its inputs back', () => {
    const context = run(landmark('lenet-5'));
    const c3 = context.plan.findIndex((entry) => entry.title.startsWith('C3'));
    const built = buildNetScope(
      { kind: 'unit', step: c3, pick: { channel: 7, y: 4, x: 5 } },
      context,
    )!;
    const text = textOf(built.calc);
    // C3's filters read only some of S2's maps; every product is written out.
    const products = built.calc.steps[0]!.lines[0]!;
    expect(lineText(products).split('×').length - 1).toBeGreaterThanOrEqual(25 * 3);
    expect(text).toContain('Add the bias');
    // The window's values open the subsampling units that made them.
    expect(
      openers(built.calc).some((scope) => scope.kind === 'unit' && scope.step === c3 - 1),
    ).toBe(true);
  });

  it('opens the answer with its probability, and names classes', () => {
    const context = run(landmark('lenet-5'), undefined, [
      '0',
      '1',
      '2',
      '3',
      '4',
      '5',
      '6',
      '7',
      '8',
      '9',
    ]);
    const last = context.plan.length - 1;
    const model = buildNetScope({ kind: 'model' }, { ...context, modelStep: last })!;
    expect(textOf(model.calc)).toMatch(/answer = \d/);
    const unit = buildNetScope(
      { kind: 'unit', step: last, pick: { channel: 4, y: 0, x: 0 } },
      context,
    )!;
    // LeNet-5 answers by distance to each class's stored pattern.
    expect(textOf(unit.calc)).toContain('c(4) = [');
    expect(textOf(unit.calc)).toContain('Square each difference');
  });

  it('says when a step is skipped', () => {
    const context = run(landmark('lenet-5'));
    const steps = context.steps.slice();
    steps[1] = { ...steps[1]!, skipped: true };
    const built = buildNetScope({ kind: 'layer', step: 1 }, { ...context, steps })!;
    expect(built.calc.steps.map((step) => step.title)).toEqual(['Skipped']);
  });

  it('writes out local response normalization and max pooling', () => {
    const context = run(landmark('alexnet'));
    const norm = context.steps.findIndex(
      (entry) => context.spec.layers[entry.layer]!.kind === 'norm',
    );
    const pool = context.steps.findIndex(
      (entry) => context.spec.layers[entry.layer]!.kind === 'pool',
    );
    const seen = new Set<string>();
    check(context, { kind: 'unit', step: norm, pick: { channel: 10, y: 4, x: 9 } }, 0, seen);
    check(context, { kind: 'unit', step: pool, pick: { channel: 2, y: 6, x: 3 } }, 0, seen);
    const text = textOf(
      buildNetScope({ kind: 'unit', step: norm, pick: { channel: 10, y: 4, x: 9 } }, context)!.calc,
    );
    expect(text).toContain('Add up the squares');
  });

  it('writes out every stage inside residual blocks', () => {
    const spec: NetworkSpec = {
      layers: [
        { kind: 'input', name: 'Image', shape: [3, 12, 12], description: 'test' },
        { kind: 'conv', name: 'conv1', filters: 8, kernel: 3, padding: 1, bias: 'none' },
        { kind: 'norm', name: 'bn1', op: 'batch', activation: 'relu' },
        { kind: 'pool', name: 'pool', op: 'max', size: 3, stride: 2, padding: 1 },
        { kind: 'residual', name: 'stage1', blocks: 2, width: 4, expansion: 4, stride: 1 },
        { kind: 'residual', name: 'stage2', blocks: 1, width: 4, expansion: 4, stride: 2 },
        { kind: 'global-pool', name: 'avgpool' },
        { kind: 'dense', name: 'fc', units: 5, activation: 'softmax' },
      ],
    };
    const context = run(spec);
    expect(checkNetwork(context, 3)).toBeGreaterThan(60);
    const block = context.plan.findIndex(
      (entry) => context.spec.layers[entry.layer]!.kind === 'residual',
    );
    const seen = new Set<string>();
    for (const stage of ['reduced', 'middle', 'expanded', 'shortcut'] as const)
      check(context, { kind: 'res', step: block, stage, channel: 3, y: 2, x: 1 }, 1, seen);
  });

  for (const norm of ['post', 'pre'] as const) {
    it(`writes out a ${norm}-norm transformer down to each head and layer norm`, () => {
      const spec: NetworkSpec = {
        layers: [
          {
            kind: 'embedding',
            name: 'Source embedding',
            vocab: 40,
            width: 8,
            positions: { kind: 'sinusoidal' },
          },
          {
            kind: 'transformer',
            name: 'Encoder',
            role: 'encoder',
            layers: 2,
            heads: 2,
            ffn: 12,
            norm,
          },
          {
            kind: 'embedding',
            name: 'Target embedding',
            vocab: 40,
            width: 8,
            shares: 'Source embedding',
            positions: { kind: 'sinusoidal' },
          },
          {
            kind: 'transformer',
            name: 'Decoder',
            role: 'decoder',
            layers: 2,
            heads: 2,
            ffn: 12,
            attends: 'Encoder',
            norm,
          },
          {
            kind: 'dense',
            name: 'Output',
            units: 40,
            bias: false,
            shares: 'Source embedding',
            activation: 'softmax',
          },
        ],
      };
      const context = run(spec, sentenceInput(spec, 'the cat sat on the mat', 'die katze', false));
      expect(checkNetwork(context, 2)).toBeGreaterThan(50);
      const decoder = context.plan.findIndex(
        (entry) => context.spec.layers[entry.layer]!.name === 'Decoder',
      );
      const seen = new Set<string>();
      for (const position of [0, 1]) {
        const at = { ...context, position };
        check(at, { kind: 'attention', step: decoder, which: 'self' }, 2, seen);
        check(at, { kind: 'attention', step: decoder, which: 'cross' }, 2, seen);
      }
      const stages =
        norm === 'post'
          ? (['afterSelf', 'afterCross', 'afterFf'] as const)
          : (['selfInput', 'crossInput', 'ffInput', 'finalNorm'] as const);
      const last = context.plan.findLastIndex(
        (entry) => context.spec.layers[entry.layer]!.name === 'Decoder',
      );
      for (const stage of stages)
        check(context, { kind: 'tnorm', step: last, stage, index: 3, position: 1 }, 0, seen);
    });
  }

  for (const cell of ['lstm', 'gru', 'simple'] as const) {
    it(`writes out a ${cell} unit from its gates, starting from the encoder's state`, () => {
      const spec: NetworkSpec = {
        layers: [
          { kind: 'embedding', name: 'Source embedding', vocab: 30, width: 6 },
          { kind: 'recurrent', name: 'Encoder', cell, units: 5, layers: 2 },
          { kind: 'embedding', name: 'Target embedding', vocab: 30, width: 6 },
          { kind: 'recurrent', name: 'Decoder', cell, units: 5, layers: 2, state: 'Encoder' },
          { kind: 'dense', name: 'Softmax', units: 30, activation: 'softmax' },
        ],
      };
      const context = run(spec, sentenceInput(spec, 'the cat sat on the mat', 'le chat', true));
      expect(checkNetwork(context, 2)).toBeGreaterThan(30);
      const decoder = context.plan.findIndex(
        (entry) => context.spec.layers[entry.layer]!.name === 'Decoder',
      );
      const seen = new Set<string>();
      // The first word of the decoder starts from the encoder's last state.
      check(context, { kind: 'unit', step: decoder, pick: { channel: 2, y: 0, x: 0 } }, 1, seen);
      check(context, { kind: 'unit', step: decoder, pick: { channel: 4, y: 1, x: 0 } }, 1, seen);
    });
  }
});
