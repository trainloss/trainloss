import type { ArchitectureSpec } from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import type { Calc, Line } from '../../calc/plain';
import type { InferenceTrace } from '../../inference';
import { buildScope } from '../calc';
import { MODEL, scopeNeeds, type Scope } from '../scopes';
import { smallLoaded, smallPass } from './details';
import { FAMILY_SPECS } from './fixtures';
import { smallText } from './lesson';
import { smallAblation, smallHead, toFullParts } from './mapping';
import { NO_ABLATION } from './model';
import { trainSmallest } from './train';

const WORDS = ['The', ' capital', ' of', ' France', ' is'];
const NEXT = [' Paris', ' the', ' a', ' Berlin', ' now'];

/** A full model's trace of the text, as the engine reports it. */
function fullTrace(spec: ArchitectureSpec, words: string[]): InferenceTrace {
  const ids = new Map<string, number>();
  const idOf = (text: string) => {
    if (!ids.has(text)) ids.set(text, 1000 + ids.size * 7);
    return ids.get(text)!;
  };
  const tokens = words.map((text) => ({ id: idOf(text), text }));
  const next =
    spec.stack === 'decoder'
      ? NEXT.map((text, rank) => ({ id: idOf(text), prob: 0.3 / (rank + 1) }))
      : null;
  return {
    id: 42,
    device: 'cpu',
    dtype: 'float32',
    tokens,
    truncated: false,
    layerCount: spec.layers,
    headCount: spec.heads,
    residualNorms: new Float32Array(),
    updateNorms: new Float32Array(),
    heads: { spread: new Float32Array(), previous: new Float32Array(), first: new Float32Array() },
    lens: null,
    next,
    texts: new Map([...ids].map(([text, id]) => [id, text])),
    elapsedMs: 1,
    cached: false,
    untrained: false,
    adapted: null,
    hiddenSize: spec.hiddenSize,
    sampleDims: 0,
    residualSample: null,
    embeddingSample: null,
    parts: null,
  };
}

function train(spec: ArchitectureSpec, words = WORDS) {
  const trace = fullTrace(spec, words);
  const text = smallText(
    trace.tokens,
    trace.next?.map((entry) => ({ id: entry.id, text: trace.texts.get(entry.id)! })) ?? null,
    spec.stack === 'decoder',
  );
  const trained = trainSmallest(spec, text.vocab.length, text.ids.length, text.lesson);
  return { trace, text, trained };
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

describe('the small model', () => {
  for (const [family, spec] of Object.entries(FAMILY_SPECS)) {
    it(`learns the text with the fewest numbers for ${family}`, () => {
      const { trained } = train(spec);
      expect(trained.works).toBe(true);
      // Two heads, each with at least a pair of numbers when positions turn them.
      expect(trained.shape.heads).toBe(2);
      expect(trained.shape.hidden).toBe(4);
      expect(trained.shape.layers).toBe(spec.layers);
      // Every smaller size it tried could not learn the text.
      expect(trained.tried.slice(0, -1).every((entry) => !entry.works)).toBe(true);
      const first = trained.snapshots[0]!;
      const last = trained.snapshots[trained.snapshots.length - 1]!;
      expect(first.step).toBe(0);
      expect(last.loss).toBeLessThan(0.05);
      expect(first.loss).toBeGreaterThan(10 * last.loss);
    });
  }

  it('writes every part of each family from the small model’s numbers', () => {
    for (const [family, spec] of Object.entries(FAMILY_SPECS)) {
      const { trace, text, trained } = train(spec);
      const pass = smallPass(trained, text, trained.snapshots.length - 1, trace, NO_ABLATION);
      const small = pass.trace;
      if (spec.stack === 'decoder') {
        // It predicts what the full model did, with most of the probability.
        expect(small.texts.get(small.next![0]!.id), family).toBe(' Paris');
        expect(small.next![0]!.prob, family).toBeGreaterThan(0.5);
      }
      const seen = new Set<string>();
      const kinds = new Set<string>();
      const position = small.tokens.length - 1;
      const check = (scope: Scope, modelStep: number, depth: number) => {
        const key = `${modelStep}:${JSON.stringify(scope)}`;
        if (seen.has(key)) return;
        seen.add(key);
        kinds.add(scope.kind);
        const needs = scopeNeeds(
          scope,
          position,
          small,
          scope.kind === 'model' ? modelStep : null,
          {
            intermediate: pass.shape.inner,
            gated: pass.shape.gated,
          },
        );
        const built = buildScope(
          scope,
          {
            trace: small,
            position,
            vocab: pass.shape.vocab,
            intermediate: pass.shape.inner,
            positions: spec.position,
            modelStep,
            loaded: smallLoaded(pass, needs),
            loss: {
              terms: pass.loss.terms.map((term) => term.prob),
              value: pass.loss.value,
              task: 'next',
            },
            readout: pass.shape.causal
              ? {
                  probs: pass.readout.map((states) => states[position]!),
                  target: pass.targets[position] ?? null,
                  norm: pass.params.finalNorm !== null,
                  project: pass.params.projectOut !== null,
                }
              : null,
            training: { step: pass.step, last: pass.step, next: pass.trained },
          },
          WORDS.join(''),
        );
        expect(built, `${family} ${key}`).not.toBeNull();
        const written = textOf(built!.calc);
        expect(written, `${family} ${key}`).not.toMatch(/NaN|…/);
        // Each number the calculation works out agrees with what the small model computed.
        expect(written, `${family} ${key}`).not.toContain('the model computed');
        if (depth > 0)
          for (const next of spread(openers(built!.calc), 5)) check(next, modelStep, depth - 1);
      };
      const steps = 2 + small.layerCount + (small.next ? 1 : 0);
      for (const modelStep of [0, 1, 2, steps - 2, steps - 1]) check(MODEL, modelStep, 4);
      for (const kind of ['embedding', 'layer', 'attention', 'head', 'mlp', 'weighted'])
        expect(kinds, `${family} ${kind}`).toContain(kind);
      if (spec.stack === 'decoder') expect(kinds, family).toContain('logit');
    }
  }, 120000);

  it('starts from weights that do worse, and comes closer to the trained ones step by step', () => {
    const spec = FAMILY_SPECS['gpt2']!;
    const { trace, text, trained } = train(spec);
    const passes = trained.snapshots.map((_, at) =>
      smallPass(trained, text, at, trace, NO_ABLATION),
    );
    const first = passes[0]!;
    const last = passes[passes.length - 1]!;
    expect(first.loss.value).toBeGreaterThan(1);
    expect(last.loss.value).toBeLessThan(0.05);
    expect(last.distance).toBe(0);
    expect(first.distance).toBeGreaterThan(passes[Math.floor(passes.length / 2)]!.distance);
    // The loss is the average of −log p of each next token.
    const mean = last.loss.terms.reduce((sum, term) => sum + -Math.log(term.prob), 0) / 5;
    expect(last.loss.value).toBeCloseTo(mean, 10);
  });

  it('reads out each point of the stream as the output does, toward the right token', () => {
    const spec = FAMILY_SPECS['gpt2']!;
    const { trace, text, trained } = train(spec);
    const last = smallPass(trained, text, trained.snapshots.length - 1, trace, NO_ABLATION);
    const n = text.ids.length;
    expect(last.readout).toHaveLength(spec.layers + 1);
    // The last point of the stream read out is the model's own output.
    const top = last.trace.next![0]!;
    expect(last.readout[spec.layers]![n - 1]![top.id]).toBeCloseTo(top.prob, 10);
    // After the last token it should predict what the full model did.
    const right = last.targets[n - 1]!;
    expect(last.trace.texts.get(right)).toBe(' Paris');
    expect(last.readout[spec.layers]![n - 1]![right]!).toBeGreaterThan(
      last.readout[0]![n - 1]![right]!,
    );
    // Before training ends, it says what the weights training ended with predict.
    const start = smallPass(trained, text, 0, trace, NO_ABLATION);
    expect(start.trained).toEqual({
      step: trained.snapshots[trained.snapshots.length - 1]!.step,
      id: top.id,
      prob: expect.closeTo(top.prob, 10),
    });
  });

  it('learns from repeated tokens, which only attention can tell apart', () => {
    const spec = FAMILY_SPECS['qwen2']!;
    const words = ['One', ',', ' two', ',', ' three', ',', ' four', ','];
    const { text, trained } = train(spec, words);
    expect(text.vocab.filter((entry) => entry.text === ',')).toHaveLength(1);
    expect(trained.works).toBe(true);
  });

  it('switches off a small head only when every full head it stands for is off', () => {
    expect(smallHead(0, 12, 2)).toBe(0);
    expect(smallHead(5, 12, 2)).toBe(0);
    expect(smallHead(6, 12, 2)).toBe(1);
    const some = smallAblation({ skip: [3], heads: { '1': [0, 1, 2] } }, 12, 2);
    expect([...some.skip]).toEqual([3]);
    expect(some.heads.size).toBe(0);
    const all = smallAblation({ skip: [], heads: { '1': [6, 7, 8, 9, 10, 11] } }, 12, 2);
    expect([...all.heads.get(1)!]).toEqual([1]);
    expect(toFullParts([{ kind: 'heads', layer: 1, head: 1 }], 12, 2)).toEqual([
      { kind: 'heads', layer: 1 },
    ]);
  });
});
