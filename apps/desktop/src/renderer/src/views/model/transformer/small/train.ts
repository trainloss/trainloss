import type { ArchitectureSpec } from '@trainloss/models';
import {
  createParams,
  hiddenSizes,
  lessonLoss,
  smallShape,
  type Forward,
  type Lesson,
  type Params,
  type SmallShape,
} from './model';
import { Tape } from './tensor';

/**
 * Training the small model on one text: Adam, from seeded starting weights, until every
 * token it should predict is its top choice. The weights are kept at a few steps on the
 * way, so the calculation can be written with the weights at the start, at the end, or
 * anywhere between.
 */

export const SEED = 20251219;
const LEARNING_RATE = 0.01;
const BETAS = [0.9, 0.99] as const;
const MAX_STEPS = 600;
/** Blocks that normalize after adding need the rate to rise slowly at first. */
const WARMUP = 20;
/** Training stops once the model predicts every token and the loss is this low. */
const GOOD_LOSS = 0.05;
/** How long the search for the smallest vector that works may take, in milliseconds. */
const BUDGET_MS = 6000;

export interface Snapshot {
  step: number;
  loss: number;
  values: Float64Array;
}

export interface Trained {
  shape: SmallShape;
  snapshots: Snapshot[];
  /** The loss at every step of training. */
  losses: number[];
  /** Whether the trained model predicts every token of the lesson. */
  works: boolean;
  /** Each vector size tried, smallest first, and how it did. */
  tried: { hidden: number; loss: number; works: boolean }[];
}

/** The steps whose weights are kept: closer together at the start, where most changes. */
export function snapshotSteps(last: number): number[] {
  const steps = new Set<number>([0, last]);
  for (let step = 1; step < last; step = Math.ceil(step * 1.45)) steps.add(step);
  return [...steps].sort((a, b) => a - b);
}

/** Whether every position with a target scores it highest, with at least half the chance. */
export function predictsAll(passes: Forward[], lesson: Lesson): boolean {
  return lesson.every((example, e) => {
    const logits = passes[e]!.logits;
    return example.targets.every((target, i) => {
      if (target === null) return true;
      const row = logits.row(i);
      let top = 0;
      for (let j = 1; j < row.length; j += 1) if (row[j]! > row[top]!) top = j;
      if (top !== target) return false;
      let total = 0;
      for (let j = 0; j < row.length; j += 1) total += Math.exp(row[j]! - row[top]!);
      return 1 / total >= 0.5;
    });
  });
}

/** Whether the loss has stopped falling: under 2% lower than 100 steps before, after 200. */
function stalled(losses: number[]): boolean {
  const n = losses.length;
  return n > 200 && losses[n - 1]! > 0.98 * losses[n - 101]!;
}

/** Trains one small model, keeping its weights at the snapshot steps. */
export interface TrainOptions {
  seed?: number;
  rate?: number;
  /** Steps over which the learning rate rises from 0 to its full value. */
  warmup?: number;
  steps?: number;
  /** When to give up, as a `performance.now()` time. */
  deadline?: number;
}

export function trainShape(
  shape: SmallShape,
  lesson: Lesson,
  options: TrainOptions = {},
): Omit<Trained, 'tried'> {
  const seed = options.seed ?? SEED;
  const rate = options.rate ?? LEARNING_RATE;
  const warmup = options.warmup ?? WARMUP;
  const maxSteps = options.steps ?? MAX_STEPS;
  const deadline = options.deadline ?? Infinity;
  const params: Params = createParams(shape, seed);
  const size = params.values.length;
  const first = new Float64Array(size);
  const second = new Float64Array(size);
  const losses: number[] = [];
  const snapshots: Snapshot[] = [];
  const schedule = new Set(snapshotSteps(maxSteps));
  let works = false;
  for (let step = 0; step <= maxSteps; step += 1) {
    params.grads.fill(0);
    const tape = new Tape();
    const { loss, passes } = lessonLoss(tape, shape, params, lesson);
    const value = loss.data[0]!;
    losses.push(value);
    works = predictsAll(passes, lesson);
    const done =
      (works && value < GOOD_LOSS) ||
      step === maxSteps ||
      stalled(losses) ||
      performance.now() > deadline;
    if (done || schedule.has(step))
      snapshots.push({ step, loss: value, values: params.values.slice() });
    if (done) break;
    tape.backward(loss);
    // Gradients are clipped to a norm of 1, as most training scripts do.
    let norm = 0;
    for (let i = 0; i < size; i += 1) norm += params.grads[i]! ** 2;
    const clip = Math.min(1, 1 / Math.max(Math.sqrt(norm), 1e-12));
    const t = step + 1;
    const lr = rate * Math.min(1, t / Math.max(1, warmup));
    const fix1 = 1 - BETAS[0] ** t;
    const fix2 = 1 - BETAS[1] ** t;
    for (let i = 0; i < size; i += 1) {
      const g = params.grads[i]! * clip;
      first[i] = BETAS[0] * first[i]! + (1 - BETAS[0]) * g;
      second[i] = BETAS[1] * second[i]! + (1 - BETAS[1]) * g * g;
      params.values[i]! -= (lr * (first[i]! / fix1)) / (Math.sqrt(second[i]! / fix2) + 1e-8);
    }
  }
  return { shape, snapshots, losses, works };
}

/**
 * The smallest small model that learns the lesson: vector sizes are tried from the
 * smallest up until one predicts every token. If none does within the time allowed, the
 * one with the lowest loss is kept.
 */
export function trainSmallest(
  spec: ArchitectureSpec,
  vocab: number,
  tokens: number,
  lesson: Lesson,
  budgetMs = BUDGET_MS,
): Trained {
  const deadline = performance.now() + budgetMs;
  const tried: Trained['tried'] = [];
  let best: Omit<Trained, 'tried'> | null = null;
  for (const hidden of hiddenSizes(spec)) {
    const result = trainShape(smallShape(spec, hidden, vocab, tokens), lesson, { deadline });
    const loss = result.losses[result.losses.length - 1]!;
    tried.push({ hidden, loss, works: result.works });
    const bestLoss = best ? best.losses[best.losses.length - 1]! : Infinity;
    if (!best || (result.works && !best.works) || (result.works === best.works && loss < bestLoss))
      best = result;
    if (result.works || performance.now() > deadline) break;
  }
  return { ...best!, tried };
}
