import { analyzeNetwork, type NetworkSpec } from '../network';
import { LETTER_STROKES, photocells, transformStrokes } from './inputs';
import { moduleNames, networkParameters } from './parameters';
import { unit } from './random';
import { runNetwork } from './run';
import { NetworkWeights } from './weights';

/**
 * Trains a perceptron's response layer with Rosenblatt's rule, the way the Mark I
 * learned: every earlier layer stays fixed, and a response unit that answers wrongly has
 * the active association units added to or taken from its weights.
 */

export interface PerceptronTraining {
  trained: Map<string, Float32Array>;
  /** Share of held-out letters whose own response unit has the largest sum. */
  accuracy: number;
  epochs: number;
  examples: number;
  /** Held-out letters the accuracy is measured on. */
  tested: number;
  note: string;
}

const PER_LETTER = 40;
const HELD_OUT = 12;
const MAX_EPOCHS = 60;

function letterExamples(size: number, count: number, salt: number) {
  const examples: { image: Float32Array; label: number }[] = [];
  LETTER_STROKES.forEach((strokes, label) => {
    for (let n = 0; n < count; n += 1) {
      const r = (k: number) => unit(salt + label * 7919 + n * 31, k);
      const moved = transformStrokes(
        strokes,
        (r(0) - 0.5) * 0.16,
        (r(1) - 0.5) * 0.16,
        0.85 + r(2) * 0.25,
        (r(3) - 0.5) * 20,
      );
      examples.push({ image: photocells(moved, size, 0.9 + r(4) * 0.6), label });
    }
  });
  return examples;
}

/** True when a network ends in a trainable layer of threshold units after fixed ones. */
export function isPerceptron(spec: NetworkSpec): boolean {
  const last = spec.layers[spec.layers.length - 1];
  const first = spec.layers[0];
  return (
    first?.kind === 'input' &&
    first.shape.length === 3 &&
    last?.kind === 'dense' &&
    last.activation === 'threshold' &&
    !last.fixed &&
    spec.layers.slice(1, -1).every((layer) => layer.kind === 'dense' && layer.fixed)
  );
}

export function trainPerceptron(spec: NetworkSpec): PerceptronTraining {
  const analysis = analyzeNetwork(spec);
  const parameters = networkParameters(spec, analysis);
  const fixed = new NetworkWeights(parameters);
  const input = spec.layers[0]!;
  if (input.kind !== 'input') throw new Error('A perceptron reads an image');
  const [, size] = input.shape as [number, number, number];
  const last = spec.layers.length - 1;
  const layer = spec.layers[last]!;
  if (layer.kind !== 'dense') throw new Error('A perceptron ends in response units');
  const name = moduleNames(spec)[last]!;
  const featuresOf = (image: Float32Array) => {
    const steps = runNetwork(
      spec,
      fixed,
      { kind: 'tensor', tensor: { shape: input.shape.slice(), data: image } },
      {},
      analysis,
    );
    return steps[steps.length - 2]!.output.data;
  };
  const train = letterExamples(size, PER_LETTER, 1).map((example) => ({
    features: featuresOf(example.image),
    label: example.label,
  }));
  const width = train[0]!.features.length;
  const units = layer.units;
  const weights = new Float32Array(units * width);
  const bias = (layer.bias ?? true) ? new Float32Array(units) : null;
  const sum = (u: number, features: Float32Array) => {
    let total = bias ? bias[u]! : 0;
    for (let i = 0; i < width; i += 1) total += weights[u * width + i]! * features[i]!;
    return total;
  };
  let epochs = 0;
  for (; epochs < MAX_EPOCHS; epochs += 1) {
    let mistakes = 0;
    for (const { features, label } of train) {
      for (let u = 0; u < units; u += 1) {
        const fired = sum(u, features) > 0;
        const wanted = u === label;
        if (fired === wanted) continue;
        mistakes += 1;
        const sign = wanted ? 1 : -1;
        for (let i = 0; i < width; i += 1) weights[u * width + i]! += sign * features[i]!;
        if (bias) bias[u]! += sign;
      }
    }
    if (!mistakes) {
      epochs += 1;
      break;
    }
  }
  const test = letterExamples(size, HELD_OUT, 99);
  let correct = 0;
  for (const example of test) {
    const features = featuresOf(example.image);
    let best = 0;
    for (let u = 1; u < units; u += 1) if (sum(u, features) > sum(best, features)) best = u;
    if (best === example.label) correct += 1;
  }
  const trained = new Map<string, Float32Array>([[`${name}.weight`, weights]]);
  if (bias) trained.set(`${name}.bias`, bias);
  const accuracy = correct / test.length;
  return {
    trained,
    accuracy,
    epochs,
    examples: train.length,
    tested: test.length,
    note: `Trained by TrainLoss with the perceptron rule on ${train.length} generated letters (${LETTER_STROKES.length} letters, shifted, scaled and tilted) for ${epochs} passes. It picks the right letter for ${Math.round(accuracy * 100)}% of ${test.length} letters it did not train on.`,
  };
}
