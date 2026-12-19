import { describe, expect, it } from 'vitest';
import { decodeFloat32 } from '../../../lib/binary';
import type { Calc, Line } from '../calc/plain';
import { decodeTrace, type InferenceTrace } from '../inference';
import { buildScope, type BuildContext } from './calc';
import {
  decodeEmbedding,
  decodeLayer,
  decodeOutput,
  needKey,
  type Loaded,
  type Need,
} from './detail';
import gpt2Fixture from './fixtures/tiny-gpt2.json?raw';
import llamaFixture from './fixtures/tiny-llama.json?raw';
import { MODEL, scopeName, scopeNeeds, type Scope } from './scopes';

/**
 * The fixtures hold what the engine answered for two tiny random models (see
 * python/scripts/calc_fixtures.py): every record for every token and layer, and every
 * weight row the calculations can ask for.
 */
interface Fixture {
  trace: Parameters<typeof decodeTrace>[0];
  intermediate: number;
  layers: { layer: number; position: number; record: Record<string, unknown> }[];
  embeddings: { position: number; record: Record<string, unknown> }[];
  output: Record<string, unknown>;
  weights: {
    layer: number;
    matrix: string;
    index: number;
    axis: string;
    record: { values: string; bias: number | null };
  }[];
}

const TEXT = 'the cat sat';

function fixture(name: 'llama' | 'gpt2') {
  const raw = JSON.parse(name === 'llama' ? llamaFixture : gpt2Fixture) as Fixture;
  const trace = decodeTrace(raw.trace);
  /** The engine's answer to one need, decoded as the app decodes it, or undefined. */
  const answer = (need: Need): unknown => {
    switch (need.kind) {
      case 'layer': {
        const found = raw.layers.find(
          (entry) => entry.layer === need.layer && entry.position === need.position,
        );
        return found && decodeLayer(found.record);
      }
      case 'embedding': {
        const found = raw.embeddings.find((entry) => entry.position === need.position);
        return found && decodeEmbedding(found.record);
      }
      case 'output':
        return decodeOutput(raw.output);
      case 'weights': {
        const found = raw.weights.find(
          (entry) =>
            entry.layer === need.layer &&
            entry.matrix === need.matrix &&
            entry.index === need.index &&
            entry.axis === need.axis,
        );
        return found && { values: decodeFloat32(found.record.values), bias: found.record.bias };
      }
    }
  };
  return {
    trace,
    answer,
    intermediate: raw.intermediate,
    gated: name === 'llama',
    vocab: raw.output['vocab'] as number,
  };
}

function lineText(line: Line<Scope>): string {
  return `${line.lead} ${line.pieces.map((piece) => (typeof piece === 'string' ? piece : piece.text)).join('')}`;
}

function textOf(calc: Calc<Scope>): string {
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

function openers(calc: Calc<Scope>): Scope[] {
  const found: Scope[] = [];
  for (const line of [...calc.input, ...calc.steps.flatMap((step) => step.lines), ...calc.output])
    for (const piece of line.pieces) if (typeof piece !== 'string') found.push(piece.open);
  for (const step of calc.steps) if (step.open) found.push(step.open.target);
  return found;
}

function spread<T>(items: T[], count: number): T[] {
  if (items.length <= count) return items;
  return Array.from(
    { length: count },
    (_, at) => items[Math.round((at * (items.length - 1)) / (count - 1))]!,
  );
}

function walk(name: 'llama' | 'gpt2', positions: 'rotary' | 'learned') {
  const { trace, answer, intermediate, gated, vocab } = fixture(name);
  const seen = new Set<string>();
  const kinds = new Set<string>();

  const contextFor = (scope: Scope, position: number, modelStep: number): BuildContext => {
    const loaded: Loaded = new Map();
    for (const need of scopeNeeds(
      scope,
      position,
      trace,
      scope.kind === 'model' ? modelStep : null,
      { intermediate, gated },
    )) {
      const value = answer(need);
      if (value === undefined)
        throw new Error(`The fixture has no answer for ${JSON.stringify(need)}`);
      loaded.set(needKey(trace, need), value);
    }
    return { trace, position, vocab, intermediate, positions, modelStep, loaded };
  };

  /** Builds a part, checks it, and opens some of its numbers `depth` levels down. */
  const check = (scope: Scope, position: number, modelStep: number, depth: number) => {
    const key = `${position}:${modelStep}:${JSON.stringify(scope)}`;
    if (seen.has(key)) return;
    seen.add(key);
    kinds.add(scope.kind);
    const built = buildScope(scope, contextFor(scope, position, modelStep), TEXT);
    expect(built, key).not.toBeNull();
    const calc = built!.calc;
    expect(calc.steps.length, key).toBeGreaterThan(0);
    expect(built!.lights).toHaveLength(calc.steps.length);
    const text = textOf(calc);
    // Every number is written out, and every result is what the model computed.
    expect(text, key).not.toMatch(/…|\.\.\./);
    expect(text, key).not.toMatch(/NaN/);
    expect(text, key).not.toContain('the model computed');
    expect(calc.warning ?? null, key).toBeNull();
    expect(scopeName(scope, trace).length).toBeGreaterThan(0);
    if (depth > 0)
      for (const next of spread(openers(calc), 6)) check(next, position, modelStep, depth - 1);
  };

  // Every score and mixed number of every head, which a sample of the openers can miss.
  const last = trace.tokens.length - 1;
  for (let layer = 0; layer < trace.layerCount; layer += 1)
    for (let head = 0; head < trace.headCount; head += 1) {
      for (let key = 0; key <= last; key += 1)
        check({ kind: 'score', layer, head, key }, last, 0, 0);
      check({ kind: 'mix', layer, head, dim: 0 }, last, 0, 0);
    }
  const steps = 2 + trace.layerCount + (trace.next ? 1 : 0);
  for (const position of [0, trace.tokens.length - 1])
    for (let modelStep = 0; modelStep < steps; modelStep += 1)
      check(MODEL, position, modelStep, modelStep === 0 ? 0 : 4);
  return { kinds, checked: seen.size, trace };
}

describe('transformer calculations from the engine', () => {
  it('writes out a Llama-style model, from the model down to single products', () => {
    const { kinds, checked } = walk('llama', 'rotary');
    expect(checked).toBeGreaterThan(80);
    for (const kind of [
      'embedding',
      'layer',
      'attention',
      'head',
      'mlp',
      'neuron',
      'output',
      'weighted',
      'score',
      'mix',
      'logit',
      'norm',
      'finalNorm',
    ])
      expect(kinds, kind).toContain(kind);
  });

  it('writes out GPT-2, with its learned positions, biases and layer norms', () => {
    const { kinds, checked } = walk('gpt2', 'learned');
    expect(checked).toBeGreaterThan(80);
    for (const kind of [
      'embedding',
      'layer',
      'attention',
      'head',
      'mlp',
      'neuron',
      'output',
      'weighted',
      'norm',
      'finalNorm',
    ])
      expect(kinds, kind).toContain(kind);
  });

  it('turns the query and key of a rotary model, pair by pair', () => {
    const { trace, answer, intermediate, gated, vocab } = fixture('llama');
    const position = trace.tokens.length - 1;
    const scope: Scope = { kind: 'head', layer: 0, head: 1 };
    const loaded: Loaded = new Map();
    for (const need of scopeNeeds(scope, position, trace, null, { intermediate, gated }))
      loaded.set(needKey(trace, need), answer(need));
    const built = buildScope(
      scope,
      { trace, position, vocab, intermediate, positions: 'rotary', modelStep: 0, loaded },
      TEXT,
    )!;
    const text = textOf(built.calc);
    expect(text).toMatch(/cos|sin/);
    // The softmax step writes every key's share.
    expect(built.calc.steps.some((step) => /share|softmax/i.test(step.title))).toBe(true);
    expect(trace satisfies InferenceTrace).toBeTruthy();
  });
});
