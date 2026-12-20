import {
  activate as activateAll,
  batchNorm,
  convolve,
  LOCAL_RESPONSE,
  moduleNames,
  NORM_EPSILON,
  SCALED_TANH,
  sinusoids,
  type Activation,
  type LayerAnalysis,
  type NetworkSpec,
  type NetworkWeights,
  type PassStep,
  type PlannedStep,
  type Tensor,
} from '@trainloss/models';
import type { NetworkFocus } from '@trainloss/viz';
import {
  agrees,
  count,
  each,
  list,
  num,
  pairs,
  sum,
  term,
  total,
  vector,
  type Calc,
  type Line,
  type Piece,
  type Step,
} from '../calc/plain';
import { convUnit, denseUnit, normUnit, poolUnit } from './calc';
import { explainStep } from './explain';

/** Where in a step's output a value sits. */
export interface UnitPick {
  channel: number;
  /** Row and column within a map, or the position in a sequence. */
  y: number;
  x: number;
}

/**
 * The plain calculations of a network's pass, at three depths: the whole network one
 * layer per step, one layer one map (or position) per step, and one value with every
 * product of its sum. A transformer layer also opens its attention, and any weighted sum
 * inside it opens into its products.
 */

/** A number inside a transformer layer that is one weighted sum. */
export type DotSource =
  | 'ffn1'
  | 'ffn2'
  | 'self.q'
  | 'self.k'
  | 'self.v'
  | 'self.out'
  | 'self.score'
  | 'self.mix'
  | 'cross.q'
  | 'cross.k'
  | 'cross.v'
  | 'cross.out'
  | 'cross.score'
  | 'cross.mix';

export type NetScope =
  | { kind: 'model' }
  | { kind: 'layer'; step: number }
  | { kind: 'unit'; step: number; pick: UnitPick }
  | { kind: 'attention'; step: number; which: 'self' | 'cross' }
  /** One weighted sum: `index` is the output number, `key` the token it reads, `head` its head. */
  | { kind: 'dot'; step: number; source: DotSource; index: number; key: number; head: number }
  /** One number of a layer norm inside a transformer layer. */
  | { kind: 'tnorm'; step: number; stage: NormStage; index: number; position: number }
  /** One value inside a residual block: a stage of its branch, or its shortcut. */
  | { kind: 'res'; step: number; stage: ResStage; channel: number; y: number; x: number };

/** The vectors inside a transformer layer that a layer norm writes. */
export type NormStage =
  'selfInput' | 'crossInput' | 'ffInput' | 'afterSelf' | 'afterCross' | 'afterFf' | 'finalNorm';

/** The stages of a residual block's branch, and its shortcut. */
export type ResStage = 'reduced' | 'middle' | 'expanded' | 'shortcut';

type Z = NetScope;
type L = Line<Z>;
type S = Step<Z>;

const first = (...pieces: Piece<Z>[]): L => ({ lead: '', pieces });
const then = (...pieces: Piece<Z>[]): L => ({ lead: '=', pieces });
const result = (...pieces: Piece<Z>[]): L => ({ lead: '=>', pieces });

/** Above this many numbers in one line, the numbers are written without links. */
const OPEN_LIMIT = 60_000;
/** Above this many numbers, a tensor is written out one map or position at a time. */
const WHOLE_LIMIT = 6000;

export interface NetContext {
  spec: NetworkSpec;
  weights: NetworkWeights;
  analysis: { layers: LayerAnalysis[] };
  plan: PlannedStep[];
  steps: PassStep[];
  /** The step the whole-network view is at. */
  modelStep: number;
  /** The position followed in sequence steps. */
  position: number;
  /** Class names for the last layer, if the demo has them. */
  labels: readonly string[] | null;
  /** What the input is, in words. */
  about: string;
}

export interface NetBuilt {
  calc: Calc<Z>;
  /** Per step, what it lights in the 3D view. */
  lights: NetworkFocus['lit'][];
}

/**
 * A step of a calculation. Its lines can be given as a function, for steps with many
 * numbers: they are then worked out only when the step is looked at.
 */
function step(
  title: string,
  lines: L[] | (() => L[]),
  why: string,
  formula: string,
  open?: { target: Z; label: string },
): S {
  const made: S = open
    ? { title, lines: [], why, formula, open }
    : { title, lines: [], why, formula };
  if (typeof lines === 'function') {
    let cached: L[] | null = null;
    Object.defineProperty(made, 'lines', {
      get: () => (cached ??= lines()),
      enumerable: true,
    });
  } else made.lines = lines;
  return made;
}

function size(tensor: Tensor): number {
  return tensor.data.length;
}

function shapeText(tensor: Tensor, sequence: boolean): string {
  const shape = tensor.shape;
  if (shape.length === 3) {
    const [c, h, w] = shape as [number, number, number];
    return `${count(c)} ${c === 1 ? 'map' : 'maps'} of ${h} × ${w}`;
  }
  if (shape.length === 2)
    return sequence
      ? `${shape[0]} positions of ${count(shape[1]!)} numbers`
      : `${shape[0]} × ${shape[1]}`;
  return `${count(shape[0] ?? tensor.data.length)} numbers`;
}

function positionName(step: PassStep, position: number): string {
  const token = step.tokens?.[position];
  return token !== undefined ? `“${token}”` : `position ${position + 1}`;
}

/** The rows of one map, each a line; numbers open the unit that computed them. */
function mapLines(
  tensor: Tensor,
  channel: number,
  opener: ((y: number, x: number) => Z) | null,
): L[] {
  const [, height, width] = tensor.shape as [number, number, number];
  const plane = height * width;
  const values = tensor.data.subarray(channel * plane, (channel + 1) * plane);
  const open = opener && plane <= OPEN_LIMIT ? opener : null;
  return Array.from({ length: height }, (_, y) =>
    first(
      `row ${y + 1}: `,
      ...vector<Z>(
        values.subarray(y * width, (y + 1) * width),
        open ? (x) => ({ open: open(y, x) }) : undefined,
      ),
    ),
  );
}

/** A whole tensor as lines: maps row by row, positions one per line, or one vector. */
function tensorLines(tensor: Tensor, step: PassStep | null, name: string): L[] {
  if (size(tensor) > WHOLE_LIMIT)
    return [
      first(
        `${name} = ${shapeText(tensor, step?.sequence ?? false)}: ${count(size(tensor))} numbers, written out one map or position at a time when you zoom into the step`,
      ),
    ];
  if (tensor.shape.length === 3) {
    const channels = tensor.shape[0]!;
    return Array.from({ length: channels }, (_, channel) => [
      first(`${name}, map ${channel + 1}:`),
      ...mapLines(tensor, channel, null),
    ]).flat();
  }
  if (tensor.shape.length === 2) {
    const [rows, width] = tensor.shape as [number, number];
    return Array.from({ length: rows }, (_, row) =>
      first(
        `${name}(${step ? positionName(step, row) : row + 1}) = ${list(tensor.data.subarray(row * width, (row + 1) * width))}`,
      ),
    );
  }
  return [first(`${name} = ${list(tensor.data)}`)];
}

function activationOf(spec: NetworkSpec, step: PassStep): Activation | undefined {
  const layer = spec.layers[step.layer]!;
  return 'activation' in layer ? layer.activation : undefined;
}

const ACTIVATION_NAMES: Partial<Record<Activation, string>> = {
  relu: 'relu',
  sigmoid: 'sigmoid',
  tanh: 'tanh',
  'scaled-tanh': 'scaledTanh',
  gelu: 'gelu',
  threshold: 'step',
};

/** The activation applied to z, written with its numbers, or null for none. */
function activationLines(
  activation: Activation | undefined,
  z: number,
  y: number,
): { lines: L[]; why: string; formula: string } | null {
  const at = num(z);
  switch (activation) {
    case 'relu':
      return {
        lines: [first(`max(0, ${at})`), result(`y = ${num(y)}`)],
        why: 'ReLU keeps a positive sum and turns a negative one into zero.',
        formula: 'relu(z) = max(0, z)',
      };
    case 'sigmoid':
      return {
        lines: [
          first(`1 / (1 + e^(${num(-z)}))`),
          then(`1 / ${num(1 + Math.exp(-z))}`),
          result(`y = ${num(y)}`),
        ],
        why: 'The sigmoid squashes the sum into the range from 0 to 1.',
        formula: 'sigmoid(z) = 1 / (1 + e^(−z))',
      };
    case 'tanh':
      return {
        lines: [first(`tanh(${at})`), result(`y = ${num(y)}`)],
        why: 'tanh squashes the sum into the range from −1 to 1.',
        formula: 'tanh(z) = (e^z − e^(−z)) / (e^z + e^(−z))',
      };
    case 'scaled-tanh':
      return {
        lines: [
          first(`${SCALED_TANH.a} × tanh(${num(SCALED_TANH.s)} × ${term(z)})`),
          then(`${SCALED_TANH.a} × tanh(${num(SCALED_TANH.s * z)})`),
          result(`y = ${num(y)}`),
        ],
        why: `LeCun’s scaled tanh runs from −${SCALED_TANH.a} to ${SCALED_TANH.a}.`,
        formula: 'y = 1.7159 × tanh(2z / 3)',
      };
    case 'gelu':
      return {
        lines: [
          first(`0.5 × ${term(z)} × (1 + erf(${num(z / Math.SQRT2)}))`),
          result(`y = ${num(y)}`),
        ],
        why: 'GELU scales the sum by the chance that a standard normal value is below it.',
        formula: 'gelu(z) = 0.5 × z × (1 + erf(z / √2))',
      };
    case 'threshold':
      return {
        lines: [first(`${at} > 0 ? 1 : 0`), result(`y = ${num(y)}`)],
        why: 'The unit fires, giving 1, when its sum is above zero, and gives 0 otherwise.',
        formula: 'y = 1 if z > 0, else 0',
      };
    default:
      return null;
  }
}

function recordedLines(computed: number, recorded: number, silenced: boolean): L[] {
  if (silenced) return [first('this unit is switched off, so the pass sets its output to 0')];
  if (agrees(computed, recorded, 1e-3)) return [];
  return [first(`the pass recorded ${num(recorded)}`)];
}

/** Multiply each pair, add them up, add the bias: the steps of one weighted sum. */
function weightedSteps(
  inputs: ArrayLike<number>,
  weights: ArrayLike<number>,
  bias: number | null,
  inputName: string,
  weightName: string,
): { steps: S[]; value: number } {
  const products = Array.from(inputs, (value, i) => value * weights[i]!);
  const summed = total(products);
  const steps: S[] = [
    step(
      'Multiply each input by its weight',
      [first(pairs(inputs, weights, '×')), result(list(products))],
      `Each number of ${inputName} times the weight in the same place of ${weightName}.`,
      `${inputName}ᵢ × ${weightName}ᵢ`,
    ),
    step(
      'Add them up',
      [first(sum(products)), result(num(summed))],
      `All ${count(products.length)} products added together.`,
      `Σᵢ ${inputName}ᵢ × ${weightName}ᵢ`,
    ),
  ];
  if (bias !== null)
    steps.push(
      step(
        'Add the bias',
        [first(`${num(summed)} + ${term(bias)}`), result(`z = ${num(summed + bias)}`)],
        'The unit’s learned bias is added to its sum.',
        'z = Σᵢ xᵢ × wᵢ + b',
      ),
    );
  return { steps, value: summed + (bias ?? 0) };
}

// --- The whole network -------------------------------------------------------------------

function layerFormula(spec: NetworkSpec, step: PassStep): string {
  const layer = spec.layers[step.layer]!;
  const act = (activation: Activation | undefined, inner: string) =>
    activation && ACTIVATION_NAMES[activation]
      ? `${ACTIVATION_NAMES[activation]}(${inner})`
      : inner;
  switch (layer.kind) {
    case 'input':
      return 'x = the input';
    case 'conv':
      return `y = ${act(layer.activation, 'W * x + b')}: ${count(layer.filters)} filters of ${layer.kernel} × ${layer.kernel}`;
    case 'pool':
      return layer.op === 'max'
        ? `y = largest value of each ${layer.size} × ${layer.size} window`
        : layer.op === 'average'
          ? `y = mean of each ${layer.size} × ${layer.size} window`
          : `y = ${act(layer.activation, `β × (sum of each ${layer.size} × ${layer.size} window) + b`)}`;
    case 'global-pool':
      return 'y = mean of each map';
    case 'norm':
      return layer.op === 'local-response'
        ? 'y = x / (2 + 0.0001 × sum of squares of 5 neighbouring maps)^0.75'
        : `y = (x − mean) / √(variance + ε) × γ + β, ${layer.op === 'batch' ? 'per map' : 'per position'}`;
    case 'dense':
      if (layer.activation === 'rbf') return 'y = Σ (x − c)² for each class pattern c';
      if (layer.activation === 'softmax') return 'p = softmax(W · x + b)';
      return `y = ${act(layer.activation, 'W · x + b')}: ${count(layer.units)} units`;
    case 'embedding':
      return layer.positions ? 'x(t) = E[token] + P[t]' : 'x(t) = E[token]';
    case 'recurrent':
      return `h(t) = ${layer.cell === 'lstm' ? 'LSTM' : layer.cell === 'gru' ? 'GRU' : 'RNN'}(x(t), h(t − 1))`;
    case 'residual':
      return 'y = relu(F(x) + shortcut(x))';
    case 'transformer':
      return layer.norm === 'post'
        ? 'y = Norm(x′ + FF(x′)), x′ = Norm(x + Attention(x))'
        : 'y = x′ + FF(Norm(x′)), x′ = x + Attention(Norm(x))';
  }
}

function buildModel(context: NetContext): NetBuilt {
  const { spec, plan, steps, analysis } = context;
  const calcSteps: S[] = plan.map((planned, index) => {
    const done = steps[index];
    const isCurrent = index === context.modelStep;
    const entry = analysis.layers[planned.layer]!;
    if (!done)
      return step(planned.title, isCurrent ? [first('Waiting for this step to run…')] : [], '', '');
    const lines: L[] = [];
    if (isCurrent) {
      lines.push(first(layerFormula(spec, done)));
      if (done.skipped) lines.push(first('skipped: y = x'));
      const name = index === 0 ? 'x' : 'y';
      const outputLines = tensorLines(done.output, done, name);
      outputLines.forEach((line, at) => {
        if (at === 0 && outputLines.length === 1) lines.push({ ...line, lead: '=>' });
        else lines.push(line);
      });
    }
    return step(
      planned.title,
      lines,
      index === 0 ? context.about : explainStep(done, entry),
      layerFormula(spec, done),
      index === 0 ? undefined : { target: { kind: 'layer', step: index }, label: planned.title },
    );
  });
  const last = steps[plan.length - 1];
  return {
    calc: {
      input: [first(`x = ${context.about}`)],
      steps: calcSteps,
      output: last ? outputSummary(context, last) : [],
    },
    lights: calcSteps.map(() => []),
  };
}

function outputSummary(context: NetContext, step: PassStep): L[] {
  const layer = context.spec.layers[step.layer];
  const data = step.output.data;
  if (layer?.kind === 'dense' && !step.sequence && data.length <= 1000) {
    const order = Array.from(data.keys()).sort((a, b) =>
      layer.activation === 'rbf' ? data[a]! - data[b]! : data[b]! - data[a]!,
    );
    const best = order[0]!;
    const name = context.labels?.[best] ?? `unit ${best + 1}`;
    return [
      first(
        `answer = ${name} (${layer.activation === 'softmax' ? `${num(data[best]! * 100, 3)}%` : layer.activation === 'rbf' ? `distance ${num(data[best]!)}` : num(data[best]!)})`,
      ),
    ];
  }
  return [first(`y = ${shapeText(step.output, step.sequence)}`)];
}

// --- One layer ---------------------------------------------------------------------------

function inputLines(step: PassStep): L[] {
  if (!step.input) return [];
  return tensorLines(step.input, step, 'x');
}

/** Where the `flat`-th number a dense layer reads sits in the step before it. */
function flatPick(before: PassStep, flat: number, position: number): UnitPick {
  const shape = before.output.shape;
  if (shape.length === 3 && !before.sequence) {
    const [, height, width] = shape as [number, number, number];
    const plane = height * width;
    const place = flat % plane;
    return { channel: Math.floor(flat / plane), y: Math.floor(place / width), x: place % width };
  }
  if (before.sequence) return { channel: flat, y: position, x: 0 };
  return { channel: flat, y: 0, x: 0 };
}

function unitScope(index: number, pick: UnitPick): Z {
  return { kind: 'unit', step: index, pick };
}

function buildLayer(context: NetContext, index: number): NetBuilt | null {
  const { spec, weights } = context;
  const done = context.steps[index];
  if (!done) return null;
  const layer = spec.layers[done.layer]!;
  const name = moduleNames(spec)[done.layer]!;
  const output = done.output;
  const steps: S[] = [];
  const lights: NetworkFocus['lit'][] = [];
  const here: NetworkFocus['lit'] = [{ layer: done.layer, part: done.part }];
  const add = (built: S) => {
    steps.push(built);
    lights.push(here);
  };
  const activation = activationOf(spec, done);
  const actName = activation ? ACTIVATION_NAMES[activation] : undefined;

  if (done.skipped) {
    add(
      step(
        'Skipped',
        [first('y = x')],
        'This step is switched off in the Network panel: its output is its input.',
        'y = x',
      ),
    );
  } else if (output.shape.length === 3 && !done.sequence) {
    const channels = output.shape[0]!;
    for (let channel = 0; channel < channels; channel += 1) {
      const opener = done.input
        ? (y: number, x: number) => unitScope(index, { channel, y, x })
        : null;
      const lines: L[] = [];
      let why: string;
      let formula: string;
      if (layer.kind === 'conv' && done.input) {
        const calc = convUnit(spec, done, weights, channel, 0, 0);
        const k = calc.kernel;
        calc.maps.forEach((map, local) => {
          const kernel = calc.weights.subarray(local * k * k, (local + 1) * k * k);
          lines.push(
            first(
              `filter ${channel + 1} on input map ${map + 1} = [${Array.from({ length: k }, (_, row) => list(kernel.subarray(row * k, (row + 1) * k))).join(', ')}]`,
            ),
          );
        });
        if (calc.bias !== null && (layer.bias ?? 'map') === 'map')
          lines.push(first(`b = ${num(calc.bias)}`));
        lines.push(
          first(
            `map ${channel + 1} = ${actName ? `${actName}(` : ''}filter ${channel + 1} * x + b${actName ? ')' : ''}, at every window`,
          ),
        );
        why = `Filter ${channel + 1} lays its ${k} × ${k} weights on ${calc.maps.length === done.input.shape[0] ? 'every input map' : `input maps ${calc.maps.map((map) => map + 1).join(', ')}`} at each place, multiplies each value under it by its weight and adds them up, plus the bias. Click a number to see its sum.`;
        formula = 'y(r, c) = act(Σₘ Σᵢⱼ w(m, i, j) × x(m, r + i, c + j) + b)';
      } else if (layer.kind === 'pool' && done.input) {
        const opName =
          layer.op === 'max' ? 'largest value' : layer.op === 'average' ? 'mean' : 'sum';
        lines.push(
          first(
            `map ${channel + 1} = ${opName} of each ${layer.size} × ${layer.size} window of input map ${channel + 1}`,
          ),
        );
        if (layer.op === 'subsample') {
          lines.push(
            first(
              `β = ${num(weights.values(`${name}.coef`)[channel]!)}, b = ${num(weights.values(`${name}.bias`)[channel]!)}`,
            ),
          );
        }
        why = `Each value of map ${channel + 1} sums up one ${layer.size} × ${layer.size} window of the map before. Click a number to see its window.`;
        formula =
          layer.op === 'max'
            ? 'y = max(window)'
            : layer.op === 'average'
              ? 'y = Σ window / n'
              : 'y = act(β × Σ window + b)';
      } else if (layer.kind === 'norm' && done.input) {
        if (layer.op === 'batch') {
          const plane = output.data.length / channels;
          const group = done.input.data.subarray(channel * plane, (channel + 1) * plane);
          const mean = total(group) / plane;
          const variance = total(Array.from(group, (value) => (value - mean) ** 2)) / plane;
          lines.push(
            first(`mean = ${num(mean)}, variance = ${num(variance)}`),
            first(
              `γ = ${num(weights.values(`${name}.weight`)[channel]!)}, β = ${num(weights.values(`${name}.bias`)[channel]!)}`,
            ),
          );
          why = `Map ${channel + 1} is moved to mean 0 and variance 1 over its ${count(plane)} places, then scaled by γ and shifted by β. Click a number for its arithmetic.`;
          formula = 'y = (x − mean) / √(variance + ε) × γ + β';
        } else {
          why = `Each value is divided by the activity at the same place in up to ${LOCAL_RESPONSE.size} neighbouring maps. Click a number for its arithmetic.`;
          formula = `y = x / (${LOCAL_RESPONSE.k} + ${LOCAL_RESPONSE.alpha} × Σ neighbours²)^${LOCAL_RESPONSE.beta}`;
        }
      } else if (layer.kind === 'residual') {
        why =
          'The block’s branch reduces the maps, works on them and expands them again; the shortcut is added and a ReLU applied. Click a number for its arithmetic.';
        formula = 'y = relu(F(x) + shortcut(x))';
      } else {
        why = 'The input itself.';
        formula = 'x';
      }
      const made = step(
        `Map ${channel + 1}`,
        () => [...lines, ...mapLines(output, channel, opener)],
        why,
        formula,
      );
      made.group = { name: 'Maps', label: String(channel + 1) };
      add(made);
    }
  } else if (done.sequence && output.shape.length === 2) {
    const [positions, width] = output.shape as [number, number];
    if (layer.kind === 'transformer') return buildStack(context, index);
    for (let position = 0; position < positions; position += 1) {
      const row = output.data.subarray(position * width, (position + 1) * width);
      const word = positionName(done, position);
      const opener =
        done.input || layer.kind === 'embedding'
          ? (unit: number) => ({ open: unitScope(index, { channel: unit, y: position, x: 0 }) })
          : undefined;
      const lines: L[] = [];
      let why = '';
      let formula = '';
      if (layer.kind === 'embedding') {
        lines.push(
          first(`x(${word}) = ${layer.positions ? 'E[token] + P[position]' : 'E[token]'}`),
        );
        why = `${word} picks its row of the embedding table${layer.positions ? ', and the row for its position is added' : ''}.`;
        formula = layer.positions ? 'x(t) = E[token] + P[t]' : 'x(t) = E[token]';
      } else if (layer.kind === 'recurrent') {
        lines.push(
          first(
            `h(${word}) = ${layer.cell === 'lstm' ? 'LSTM' : layer.cell === 'gru' ? 'GRU' : 'RNN'}(x(${word}), h(${position > 0 ? positionName(done, position - 1) : 'start'}))`,
          ),
        );
        why = `Each of the ${count(layer.units)} units mixes ${word} with the units’ output for the word before. Click a number to see its gates.`;
        formula =
          layer.cell === 'lstm'
            ? 'c = f × c(t − 1) + i × g,  h = o × tanh(c)'
            : layer.cell === 'gru'
              ? 'h = (1 − z) × n + z × h(t − 1)'
              : 'h = tanh(W x + U h(t − 1) + b)';
      } else if (layer.kind === 'dense') {
        lines.push(
          first(
            `y(${word}) = ${layer.activation === 'softmax' ? 'softmax' : (actName ?? '')}(W · x(${word}) + b)`,
          ),
        );
        why =
          'Each unit takes a weighted sum of this position’s numbers. Click a number to see its sum.';
        formula = 'yᵢ = act(Σⱼ Wᵢⱼ xⱼ + bᵢ)';
      } else if (layer.kind === 'norm') {
        lines.push(first(`y(${word}) = (x − mean) / √(variance + ε) × γ + β`));
        why = 'The position’s numbers are moved to mean 0 and variance 1, then scaled and shifted.';
        formula = 'y = (x − mean) / √(variance + ε) × γ + β';
      }
      const shown = width > 1000 && layer.kind === 'dense' && layer.activation === 'softmax';
      if (shown) {
        const order = Array.from(row.keys())
          .sort((a, b) => row[b]! - row[a]!)
          .slice(0, 10);
        lines.push(
          ...order.map((unit) =>
            first(`p(${context.labels?.[unit] ?? `class ${unit + 1}`}) = `, {
              text: num(row[unit]!),
              open: unitScope(index, { channel: unit, y: position, x: 0 }),
            }),
          ),
          first(`the other ${count(width - order.length)} classes are less likely`),
        );
      } else {
        lines.push(
          result(`y(${word}) = `, ...vector<Z>(row, width <= OPEN_LIMIT ? opener : undefined)),
        );
      }
      add(step(word, lines, why, formula));
    }
  } else {
    // One vector: a dense layer or a global pool.
    const data = output.data;
    const opener = (unit: number) => ({ open: unitScope(index, { channel: unit, y: 0, x: 0 }) });
    if (
      layer.kind === 'dense' &&
      layer.activation === 'softmax' &&
      data.length <= OPEN_LIMIT &&
      done.input
    ) {
      const scores = Array.from(data, (_, unit) => denseUnit(spec, done, weights, unit).z);
      const top = Math.max(...scores);
      const powers = scores.map((value) => Math.exp(value - top));
      const all = total(powers);
      add(
        step(
          'Scores',
          [first('z = W · x + b'), result('z = ', ...vector<Z>(scores, opener))],
          'Each class takes a weighted sum of the inputs: its score. Click a number to see its sum.',
          'zᵢ = Σⱼ Wᵢⱼ xⱼ + bᵢ',
        ),
      );
      add(
        step(
          'Probabilities',
          [
            first(`largest score = ${num(top)}`),
            first(each(scores, (value) => `e^(${num(value)} − ${num(top)})`)),
            then(list(powers)),
            first(`total = ${sum(powers)}`),
            result(`total = ${num(all)}`),
            first(each(powers, (value) => `${num(value)} / ${num(all)}`)),
            result('p = ', ...vector<Z>(data, opener)),
          ],
          'The softmax raises e to each score and divides by the total, so the probabilities are positive and add up to 1.',
          'pᵢ = e^(zᵢ − max z) / Σⱼ e^(zⱼ − max z)',
        ),
      );
    } else {
      const formula =
        layer.kind === 'global-pool'
          ? 'yᵢ = mean of map i'
          : layer.kind === 'dense' && layer.activation === 'rbf'
            ? 'yᵢ = Σⱼ (xⱼ − cᵢⱼ)²'
            : 'yᵢ = act(Σⱼ Wᵢⱼ xⱼ + bᵢ)';
      add(
        step(
          layer.kind === 'global-pool' ? 'Average each map' : 'Weighted sums',
          [
            first(layerFormula(spec, done)),
            result('y = ', ...vector<Z>(data, data.length <= OPEN_LIMIT ? opener : undefined)),
          ],
          layer.kind === 'global-pool'
            ? 'Each map is averaged down to one number. Click a number to see its sum.'
            : `Each of the ${count(data.length)} units takes a weighted sum of all ${count(done.input?.data.length ?? 0)} inputs${actName ? ` and applies ${actName}` : ''}. Click a number to see its sum.`,
          formula,
        ),
      );
    }
  }
  return {
    calc: {
      input: inputLines(done),
      steps,
      output: tensorLines(output, done, 'y'),
    },
    lights,
  };
}

// --- A transformer layer -----------------------------------------------------------------

function rowOf(tensor: Tensor | undefined, row: number): Float32Array | null {
  if (!tensor) return null;
  const width = tensor.shape[1]!;
  return tensor.data.subarray(row * width, (row + 1) * width);
}

function buildStack(context: NetContext, index: number): NetBuilt | null {
  const { spec } = context;
  const done = context.steps[index]!;
  const layer = spec.layers[done.layer]!;
  if (layer.kind !== 'transformer') return null;
  const stages = done.stages;
  const positions = done.output.shape[0]!;
  const position = Math.min(context.position, positions - 1);
  const word = positionName(done, position);
  const here: NetworkFocus['lit'] = [{ layer: done.layer, part: done.part }];
  const steps: S[] = [];
  const row = (key: string) => rowOf(stages[key], position);
  const x = rowOf(done.input ?? undefined, position);
  const normOpener =
    (stage: NormStage) =>
    (unit: number): Z => ({ kind: 'tnorm', step: index, stage, index: unit, position });
  const dotOpener =
    (source: DotSource) =>
    (unit: number): Z => ({
      kind: 'dot',
      step: index,
      source,
      index: unit,
      key: position,
      head: 0,
    });
  const vectorStep = (
    title: string,
    name: string,
    values: Float32Array | null,
    why: string,
    formula: string,
    opener?: (unit: number) => Z,
    open?: { target: Z; label: string },
    before: L[] = [],
  ) => {
    if (!values) return;
    steps.push(
      step(
        title,
        () => [
          ...before,
          first(`${name}(${word})`),
          result(...vector<Z>(values, opener ? (unit) => ({ open: opener(unit) }) : undefined)),
        ],
        why,
        formula,
        open,
      ),
    );
  };
  /** A residual add, written number by number. */
  const addStep = (
    title: string,
    a: Float32Array | null,
    b: Float32Array | null,
    name: string,
    why: string,
    formula: string,
    sumKey: string,
  ) => {
    const summed = row(sumKey);
    if (!a || !b || !summed) return;
    steps.push(
      step(
        title,
        () => [first(pairs(a, b, '+')), result(`${name}(${word}) = ${list(summed)}`)],
        why,
        formula,
      ),
    );
  };
  const post = layer.norm === 'post';
  const attentionOpen = (which: 'self' | 'cross') => ({
    target: { kind: 'attention', step: index, which } as Z,
    label: which === 'self' ? 'Self-attention' : 'Cross-attention',
  });
  const normWhy =
    'Layer norm moves the vector’s numbers to mean 0 and variance 1, then applies a trained scale and shift. Click a number for its arithmetic.';
  const normFormula = 'Norm(v)ᵢ = (vᵢ − mean) / √(variance + ε) × γᵢ + βᵢ';
  if (!post)
    vectorStep(
      'Normalize',
      'n = Norm(x)',
      row('selfInput'),
      normWhy,
      normFormula,
      normOpener('selfInput'),
    );
  vectorStep(
    layer.role === 'decoder' ? 'Masked self-attention' : 'Self-attention',
    'a',
    row('selfOutput'),
    `Each of the ${layer.heads} heads lets ${word} read the ${layer.role === 'decoder' ? 'positions up to it' : 'other positions'} and passes on a mix of their values. Zoom in for the heads; click a number for its sum.`,
    'a = Attention(x)',
    dotOpener('self.out'),
    attentionOpen('self'),
  );
  if (post)
    vectorStep(
      'Add and normalize',
      'x′ = Norm(x + a)',
      row('afterSelf'),
      `The attention output is added to the vector and the sum normalized. ${normWhy}`,
      'x′ = Norm(x + a)',
      normOpener('afterSelf'),
    );
  else
    addStep(
      'Add',
      x,
      row('selfOutput'),
      'x′',
      'The attention output is added to the vector.',
      'x′ = x + a',
      'afterSelf',
    );
  const beforeFf = layer.attends ? 'afterCross' : 'afterSelf';
  if (layer.attends) {
    if (!post)
      vectorStep(
        'Normalize',
        'n = Norm(x′)',
        row('crossInput'),
        normWhy,
        normFormula,
        normOpener('crossInput'),
      );
    vectorStep(
      'Cross-attention',
      'c',
      row('crossOutput'),
      `The heads let ${word} read the ${layer.attends}’s output. Zoom in for the heads; click a number for its sum.`,
      'c = Attention(x′, encoder)',
      dotOpener('cross.out'),
      attentionOpen('cross'),
    );
    if (post)
      vectorStep(
        'Add and normalize',
        'x″ = Norm(x′ + c)',
        row('afterCross'),
        `The cross-attention output is added and the sum normalized. ${normWhy}`,
        'x″ = Norm(x′ + c)',
        normOpener('afterCross'),
      );
    else
      addStep(
        'Add',
        row('afterSelf'),
        row('crossOutput'),
        'x″',
        'The cross-attention output is added to the vector.',
        'x″ = x′ + c',
        'afterCross',
      );
  }
  if (!post)
    vectorStep(
      'Normalize',
      'n = Norm(x″)',
      row('ffInput'),
      normWhy,
      normFormula,
      normOpener('ffInput'),
    );
  vectorStep(
    'Feed-forward hidden units',
    'f = relu(n · W1 + b1)',
    row('ffHidden'),
    `${count(layer.ffn)} hidden units each take a weighted sum of the vector; negative sums become 0. Click a number to see its sum.`,
    'fᵢ = max(0, Σⱼ nⱼ W1ᵢⱼ + b1ᵢ)',
    dotOpener('ffn1'),
  );
  vectorStep(
    'Feed-forward output',
    'g = f · W2 + b2',
    row('ffOutput'),
    'The hidden units are summed back to the vector’s width. Click a number to see its sum.',
    'gᵢ = Σⱼ fⱼ W2ᵢⱼ + b2ᵢ',
    dotOpener('ffn2'),
  );
  if (post)
    vectorStep(
      'Add and normalize',
      'y = Norm(x″ + g)',
      row('afterFf'),
      `The feed-forward output is added and the sum normalized: the layer’s output. ${normWhy}`,
      'y = Norm(x″ + g)',
      normOpener('afterFf'),
    );
  else
    addStep(
      'Add',
      row(beforeFf),
      row('ffOutput'),
      'y',
      'The feed-forward output is added to the vector.',
      'y = x″ + g',
      'afterFf',
    );
  if (stages['finalNorm'])
    vectorStep(
      'Final norm',
      'Norm(y)',
      row('finalNorm'),
      `After its last layer the stack normalizes its output once more. ${normWhy}`,
      normFormula,
      normOpener('finalNorm'),
    );
  return {
    calc: {
      input: x ? [first(`x(${word}) = ${list(x)}`)] : [],
      steps,
      output: [first(`y(${word}) = ${list(rowOf(done.output, position) ?? new Float32Array())}`)],
    },
    lights: steps.map(() => here),
  };
}

/** What a layer norm inside a transformer layer reads, and its weights. */
function stackNorm(
  context: NetContext,
  index: number,
  stage: NormStage,
  position: number,
): {
  a: Float32Array;
  b: Float32Array | null;
  gamma: Float32Array;
  beta: Float32Array;
  aName: string;
  bName: string;
  out: string;
} | null {
  const { spec, weights } = context;
  const done = context.steps[index];
  if (!done) return null;
  const layer = spec.layers[done.layer]!;
  if (layer.kind !== 'transformer') return null;
  const name = moduleNames(spec)[done.layer]!;
  const prefix = `${name}.layers.${done.part ?? 0}`;
  const row = (key: string) => rowOf(done.stages[key], position);
  const x = rowOf(done.input ?? undefined, position);
  const normIndex = { self: 1, cross: 2, ff: layer.attends ? 3 : 2 };
  const of = (index: number) => ({
    gamma: weights.values(`${prefix}.norm${index}.weight`),
    beta: weights.values(`${prefix}.norm${index}.bias`),
  });
  const beforeFf = layer.attends ? 'afterCross' : 'afterSelf';
  const made = (
    a: Float32Array | null,
    b: Float32Array | null,
    norm: { gamma: Float32Array; beta: Float32Array },
    aName: string,
    bName: string,
    out: string,
  ) => (a ? { a, b, ...norm, aName, bName, out } : null);
  switch (stage) {
    case 'afterSelf':
      return made(x, row('selfOutput'), of(normIndex.self), 'x', 'a', 'x′');
    case 'afterCross':
      return made(row('afterSelf'), row('crossOutput'), of(normIndex.cross), 'x′', 'c', 'x″');
    case 'afterFf':
      return made(
        row(beforeFf),
        row('ffOutput'),
        of(normIndex.ff),
        layer.attends ? 'x″' : 'x′',
        'g',
        'y',
      );
    case 'selfInput':
      return made(x, null, of(normIndex.self), 'x', '', 'n');
    case 'crossInput':
      return made(row('afterSelf'), null, of(normIndex.cross), 'x′', '', 'n');
    case 'ffInput':
      return made(row(beforeFf), null, of(normIndex.ff), layer.attends ? 'x″' : 'x′', '', 'n');
    case 'finalNorm':
      return made(
        row('afterFf'),
        null,
        { gamma: weights.values(`${name}.norm.weight`), beta: weights.values(`${name}.norm.bias`) },
        'y',
        '',
        'Norm(y)',
      );
  }
}

function buildTnorm(
  context: NetContext,
  scope: Extract<NetScope, { kind: 'tnorm' }>,
): NetBuilt | null {
  const done = context.steps[scope.step];
  if (!done) return null;
  const position = Math.min(scope.position, done.output.shape[0]! - 1);
  const norm = stackNorm(context, scope.step, scope.stage, position);
  if (!norm) return null;
  const word = positionName(done, position);
  const i = scope.index;
  const values = norm.b ? Float32Array.from(norm.a, (value, at) => value + norm.b![at]!) : norm.a;
  const n = values.length;
  const mean = total(values) / n;
  const variance = total(Array.from(values, (value) => (value - mean) ** 2)) / n;
  const normalized = (values[i]! - mean) / Math.sqrt(variance + NORM_EPSILON);
  const output = normalized * norm.gamma[i]! + norm.beta[i]!;
  const v = norm.b ? 's' : norm.aName;
  const steps: S[] = [];
  if (norm.b)
    steps.push(
      step(
        'Add',
        () => [first(pairs(norm.a, norm.b!, '+')), result(`s = ${list(values)}`)],
        `The sublayer’s output ${norm.bName} is added to the vector ${norm.aName} it read.`,
        `s = ${norm.aName} + ${norm.bName}`,
      ),
    );
  steps.push(
    step(
      'Average',
      () => [first(`(${sum(values)}) / ${n}`), result(`mean = ${num(mean)}`)],
      `The mean of all ${n} numbers of ${word}’s vector.`,
      `mean = Σ ${v} / n`,
    ),
    step(
      'Variance',
      () => [
        first(`(${Array.from(values, (value) => `${term(value - mean)}²`).join(' + ')}) / ${n}`),
        result(`variance = ${num(variance)}`),
      ],
      'How spread out the numbers are: the mean of their squared distances from the mean.',
      `variance = Σ (${v} − mean)² / n`,
    ),
    step(
      `Normalize number ${i + 1}`,
      [
        first(`(${num(values[i]!)} − ${term(mean)}) / √(${num(variance)} + ${num(NORM_EPSILON)})`),
        result(`${num(normalized)}`),
      ],
      'The number moved to where it would be if the vector had mean 0 and variance 1.',
      `(${v}ᵢ − mean) / √(variance + ε)`,
    ),
    step(
      'Scale and shift',
      [
        first(`${term(normalized)} × ${term(norm.gamma[i]!)} + ${term(norm.beta[i]!)}`),
        result(`${norm.out}[${i + 1}] = ${num(output)}`),
      ],
      `The trained scale γ and shift β for number ${i + 1}.`,
      'yᵢ = x̂ᵢ × γᵢ + βᵢ',
    ),
  );
  const recorded = rowOf(done.stages[scope.stage], position)?.[i];
  const here: NetworkFocus['lit'] = [{ layer: done.layer, part: done.part }];
  return {
    calc: {
      input: [
        first(`${norm.aName}(${word}) = ${list(norm.a)}`),
        ...(norm.b ? [first(`${norm.bName}(${word}) = ${list(norm.b)}`)] : []),
        first(`γ[${i + 1}] = ${num(norm.gamma[i]!)}, β[${i + 1}] = ${num(norm.beta[i]!)}`),
      ],
      steps,
      output: [
        first(`${norm.out}(${word})[${i + 1}] = ${num(output)}`),
        ...(recorded !== undefined ? recordedLines(output, recorded, false) : []),
      ],
    },
    lights: steps.map(() => here),
  };
}

interface AttentionNumbers {
  width: number;
  heads: number;
  headWidth: number;
  keys: number;
  queryInput: Float32Array;
  keyInputs: Float32Array[];
  q: Float32Array;
  k: Float32Array[];
  v: Float32Array[];
  scores: Float32Array[];
  probs: Float32Array[];
  mixed: Float32Array;
  output: Float32Array;
  inProj: Float32Array;
  inBias: Float32Array;
  outProj: Float32Array;
  outBias: Float32Array;
  keyNames: string[];
}

/** Attention inside a network transformer layer, worked out again for one position. */
function attentionNumbers(
  context: NetContext,
  index: number,
  which: 'self' | 'cross',
): AttentionNumbers | null {
  const { spec, weights } = context;
  const done = context.steps[index];
  if (!done) return null;
  const layer = spec.layers[done.layer]!;
  if (layer.kind !== 'transformer') return null;
  const stages = done.stages;
  const position = Math.min(context.position, done.output.shape[0]! - 1);
  const queryRows = stages[which === 'self' ? 'selfInput' : 'crossInput'];
  const keyRows = which === 'self' ? queryRows : stages['memory'];
  if (!queryRows || !keyRows) return null;
  const width = queryRows.shape[1]!;
  const prefix = `${moduleNames(spec)[done.layer]}.layers.${done.part ?? 0}.${which === 'self' ? 'self_attn' : 'multihead_attn'}`;
  const inProj = weights.values(`${prefix}.in_proj_weight`);
  const inBias = weights.values(`${prefix}.in_proj_bias`);
  const outProj = weights.values(`${prefix}.out_proj.weight`);
  const outBias = weights.values(`${prefix}.out_proj.bias`);
  const causal = which === 'self' && layer.role === 'decoder';
  const keys = causal ? position + 1 : keyRows.shape[0]!;
  const heads = layer.heads;
  const headWidth = width / heads;
  const project = (x: Float32Array, block: number) => {
    const out = new Float32Array(width);
    for (let r = 0; r < width; r += 1) {
      const row = inProj.subarray((block * width + r) * width, (block * width + r + 1) * width);
      let total = inBias[block * width + r]!;
      for (let i = 0; i < width; i += 1) total += row[i]! * x[i]!;
      out[r] = total;
    }
    return out;
  };
  const queryInput = rowOf(queryRows, position)!;
  const keyInputs = Array.from({ length: keys }, (_, key) => rowOf(keyRows, key)!);
  const q = project(queryInput, 0);
  const k = keyInputs.map((x) => project(x, 1));
  const v = keyInputs.map((x) => project(x, 2));
  const scale = 1 / Math.sqrt(headWidth);
  const scores: Float32Array[] = [];
  const probs: Float32Array[] = [];
  const mixed = new Float32Array(width);
  const silenced = new Set(which === 'self' ? done.silenced : []);
  for (let head = 0; head < heads; head += 1) {
    const offset = head * headWidth;
    const row = new Float32Array(keys);
    for (let key = 0; key < keys; key += 1) {
      let total = 0;
      for (let d = 0; d < headWidth; d += 1) total += q[offset + d]! * k[key]![offset + d]!;
      row[key] = total * scale;
    }
    const top = Math.max(...row);
    const powers = Array.from(row, (value) => Math.exp(value - top));
    const all = total(powers);
    const shares = Float32Array.from(powers, (value) => value / all);
    scores.push(row);
    probs.push(shares);
    if (silenced.has(head)) continue;
    for (let key = 0; key < keys; key += 1)
      for (let d = 0; d < headWidth; d += 1)
        mixed[offset + d]! += shares[key]! * v[key]![offset + d]!;
  }
  const output = new Float32Array(width);
  for (let r = 0; r < width; r += 1) {
    let total = outBias[r]!;
    for (let i = 0; i < width; i += 1) total += outProj[r * width + i]! * mixed[i]!;
    output[r] = total;
  }
  const names =
    which === 'self'
      ? Array.from({ length: keys }, (_, key) => positionName(done, key))
      : Array.from({ length: keys }, (_, key) => {
          const label = done.attention.find((entry) => entry.label === 'Cross-attention')?.keys[
            key
          ];
          return label !== undefined ? `“${label}”` : `source ${key + 1}`;
        });
  return {
    width,
    heads,
    headWidth,
    keys,
    queryInput,
    keyInputs,
    q,
    k,
    v,
    scores,
    probs,
    mixed,
    output,
    inProj,
    inBias,
    outProj,
    outBias,
    keyNames: names,
  };
}

function buildAttention(
  context: NetContext,
  index: number,
  which: 'self' | 'cross',
): NetBuilt | null {
  const numbers = attentionNumbers(context, index, which);
  const done = context.steps[index];
  if (!numbers || !done) return null;
  const position = Math.min(context.position, done.output.shape[0]! - 1);
  const word = positionName(done, position);
  const { heads, headWidth, keyNames } = numbers;
  const here: NetworkFocus['lit'] = [{ layer: done.layer, part: done.part }];
  const dot = (source: DotSource, unit: number, key: number, head = 0): Z => ({
    kind: 'dot',
    step: index,
    source,
    index: unit,
    key,
    head,
  });
  const steps: S[] = [
    step(
      `Query for ${word}`,
      [
        first(`q = x(${word}) · Wq + bq`),
        result(
          'q = ',
          ...vector<Z>(numbers.q, (unit) => ({ open: dot(`${which}.q`, unit, position) })),
        ),
      ],
      `Each head compares a query from ${word} with a key from every position it reads. Click a number to see its sum.`,
      'qᵢ = Σⱼ xⱼ Wqᵢⱼ + bqᵢ',
    ),
    step(
      'Keys',
      numbers.k.map((values, key) =>
        first(
          `k(${keyNames[key]}) = `,
          ...vector<Z>(values, (unit) => ({ open: dot(`${which}.k`, unit, key) })),
        ),
      ),
      which === 'self'
        ? 'Every position offers a key made from its own vector.'
        : 'Every position of the encoder’s output offers a key.',
      'kᵢ = Σⱼ xⱼ Wkᵢⱼ + bkᵢ',
    ),
    step(
      'Values',
      numbers.v.map((values, key) =>
        first(
          `v(${keyNames[key]}) = `,
          ...vector<Z>(values, (unit) => ({ open: dot(`${which}.v`, unit, key) })),
        ),
      ),
      'Every position also offers a value: what it passes on.',
      'vᵢ = Σⱼ xⱼ Wvᵢⱼ + bvᵢ',
    ),
    step(
      'Scores',
      numbers.scores.map((row, head) =>
        first(
          `head ${head + 1}: s = `,
          ...vector<Z>(row, (key) => ({ open: dot(`${which}.score`, key, key, head) })),
        ),
      ),
      `Each head scores every position by the dot product of its ${headWidth} query numbers with the key’s, times 1/√${headWidth} = ${num(1 / Math.sqrt(headWidth))}.`,
      's(j) = q · k(j) / √d',
    ),
    step(
      'Shares',
      numbers.probs.map((row, head) => first(`head ${head + 1}: p = softmax(s) = ${list(row)}`)),
      'A softmax turns each head’s scores into shares that add up to 1.',
      'p(j) = e^s(j) / Σₖ e^s(k)',
    ),
    step(
      'Mix the values',
      Array.from({ length: heads }, (_, head) =>
        first(
          `head ${head + 1}: o = `,
          ...vector<Z>(numbers.mixed.subarray(head * headWidth, (head + 1) * headWidth), (d) => ({
            open: dot(`${which}.mix`, head * headWidth + d, position, head),
          })),
        ),
      ),
      'Each head adds up the values, each times its share; the heads’ results sit side by side.',
      'o = Σⱼ p(j) × v(j)',
    ),
    step(
      'Output projection',
      [
        first('a = o · Wo + bo'),
        result(
          'a = ',
          ...vector<Z>(numbers.output, (unit) => ({ open: dot(`${which}.out`, unit, position) })),
        ),
      ],
      'A last matrix mixes the heads’ results back to the vector’s width.',
      'aᵢ = Σⱼ oⱼ Woᵢⱼ + boᵢ',
    ),
  ];
  const recorded = rowOf(done.stages[which === 'self' ? 'selfOutput' : 'crossOutput'], position);
  const matches = recorded
    ? Array.from(recorded).every((value, i) => agrees(value, numbers.output[i]!, 1e-3))
    : true;
  return {
    calc: {
      input: [
        first(`x(${word}) = ${list(numbers.queryInput)}`),
        ...(which === 'cross'
          ? numbers.keyInputs.map((values, key) =>
              first(`encoder(${keyNames[key]}) = ${list(values)}`),
            )
          : []),
      ],
      steps,
      output: [first(`a = ${list(numbers.output)}`)],
      warning: matches
        ? null
        : 'Working this out again does not give exactly what the pass recorded.',
    },
    lights: steps.map(() => here),
  };
}

function buildDot(context: NetContext, scope: Extract<NetScope, { kind: 'dot' }>): NetBuilt | null {
  const { spec, weights } = context;
  const done = context.steps[scope.step];
  if (!done) return null;
  const layer = spec.layers[done.layer]!;
  if (layer.kind !== 'transformer') return null;
  const here: NetworkFocus['lit'] = [{ layer: done.layer, part: done.part }];
  const position = Math.min(context.position, done.output.shape[0]! - 1);
  const prefix = `${moduleNames(spec)[done.layer]}.layers.${done.part ?? 0}`;
  let a: ArrayLike<number>;
  let b: ArrayLike<number>;
  let bias: number | null = null;
  let aName: string;
  let bName: string;
  let label: string;
  let recorded: number | null;
  let scale: number | null = null;
  if (scope.source === 'ffn1' || scope.source === 'ffn2') {
    const first1 = scope.source === 'ffn1';
    a = rowOf(done.stages[first1 ? 'ffInput' : 'ffHidden'], position)!;
    b = weights.row(`${prefix}.${first1 ? 'linear1' : 'linear2'}.weight`, scope.index);
    bias = weights.values(`${prefix}.${first1 ? 'linear1' : 'linear2'}.bias`)[scope.index]!;
    aName = first1 ? 'n' : 'f';
    bName = `${first1 ? 'W1' : 'W2'}[${scope.index + 1}]`;
    label = first1 ? `f[${scope.index + 1}]` : `g[${scope.index + 1}]`;
    recorded = rowOf(done.stages[first1 ? 'ffHidden' : 'ffOutput'], position)![scope.index]!;
  } else {
    const which = scope.source.startsWith('self') ? 'self' : 'cross';
    const numbers = attentionNumbers(context, scope.step, which);
    if (!numbers) return null;
    const part = scope.source.split('.')[1]!;
    const { width, headWidth } = numbers;
    if (part === 'q' || part === 'k' || part === 'v') {
      const block = { q: 0, k: 1, v: 2 }[part];
      a = part === 'q' ? numbers.queryInput : numbers.keyInputs[scope.key]!;
      b = numbers.inProj.subarray(
        (block * width + scope.index) * width,
        (block * width + scope.index + 1) * width,
      );
      bias = numbers.inBias[block * width + scope.index]!;
      aName = part === 'q' ? 'x' : `x(${numbers.keyNames[scope.key]})`;
      bName = `W${part}[${scope.index + 1}]`;
      label = `${part}[${scope.index + 1}]`;
      recorded = (part === 'q' ? numbers.q : (part === 'k' ? numbers.k : numbers.v)[scope.key]!)[
        scope.index
      ]!;
    } else if (part === 'out') {
      a = numbers.mixed;
      b = numbers.outProj.subarray(scope.index * width, (scope.index + 1) * width);
      bias = numbers.outBias[scope.index]!;
      aName = 'o';
      bName = `Wo[${scope.index + 1}]`;
      label = `a[${scope.index + 1}]`;
      recorded =
        rowOf(done.stages[which === 'self' ? 'selfOutput' : 'crossOutput'], position)?.[
          scope.index
        ] ?? null;
    } else if (part === 'score') {
      const offset = scope.head * headWidth;
      a = numbers.q.subarray(offset, offset + headWidth);
      b = numbers.k[scope.key]!.subarray(offset, offset + headWidth);
      aName = `q, head ${scope.head + 1}`;
      bName = `k(${numbers.keyNames[scope.key]})`;
      label = `s(${numbers.keyNames[scope.key]})`;
      scale = 1 / Math.sqrt(headWidth);
      recorded = numbers.scores[scope.head]![scope.key]!;
    } else {
      const d = scope.index - scope.head * headWidth;
      a = numbers.probs[scope.head]!;
      b = numbers.v.map((values) => values[scope.index]!);
      aName = `p, head ${scope.head + 1}`;
      bName = `v[${d + 1}] of each position`;
      label = `o[${scope.index + 1}]`;
      recorded = numbers.mixed[scope.index]!;
    }
  }
  const { steps, value } = weightedSteps(a, b, bias, aName, bName);
  let final = value;
  if (scale !== null) {
    final = value * scale;
    steps.push(
      step(
        'Scale',
        [first(`${num(value)} × ${num(scale)}`), result(`s = ${num(final)}`)],
        'The dot product is scaled by 1/√d so scores stay in a workable range.',
        's = q · k / √d',
      ),
    );
  }
  if (scope.source === 'ffn1') {
    final = Math.max(0, value);
    steps.push(
      step(
        'ReLU',
        [first(`max(0, ${num(value)})`), result(`f = ${num(final)}`)],
        'Negative sums become 0.',
        'relu(z) = max(0, z)',
      ),
    );
  }
  return {
    calc: {
      input: [
        first(`${aName} = ${list(a)}`),
        first(`${bName} = ${list(b)}`),
        ...(bias !== null ? [first(`bias = ${num(bias)}`)] : []),
      ],
      steps,
      output: [
        first(`${label} = ${num(final)}`),
        ...(recorded !== null ? recordedLines(final, recorded, false) : []),
      ],
    },
    lights: steps.map(() => here),
  };
}

// --- One value ---------------------------------------------------------------------------

function buildUnit(
  context: NetContext,
  scope: Extract<NetScope, { kind: 'unit' }>,
): NetBuilt | null {
  const { spec, weights } = context;
  const done = context.steps[scope.step];
  if (!done) return null;
  const layer = spec.layers[done.layer]!;
  const pick = scope.pick;
  const labels = scope.step === context.plan.length - 1 ? context.labels : null;
  const here: NetworkFocus['lit'] = [{ layer: done.layer, part: done.part }];
  const silenced = done.silenced.includes(pick.channel);
  const out = done.output;
  let built: { input: L[]; steps: S[]; output: L[] } | null = null;

  if (layer.kind === 'input') {
    const at =
      out.shape.length === 3
        ? (pick.channel * out.shape[1]! + pick.y) * out.shape[2]! + pick.x
        : out.shape.length === 2
          ? pick.y * out.shape[1]! + pick.channel
          : pick.channel;
    const where =
      out.shape.length === 3
        ? `map ${pick.channel + 1}, row ${pick.y + 1}, column ${pick.x + 1}`
        : `number ${pick.channel + 1}`;
    built = {
      input: [],
      steps: [
        step(
          'Read the input',
          [first(`x(${where}) = ${num(out.data[at]!)}`)],
          'This number is part of the input itself: nothing is calculated before it.',
          'x = the input',
        ),
      ],
      output: [first(`x = ${num(out.data[at]!)}`)],
    };
  } else if (layer.kind === 'conv' && done.input) {
    const calc = convUnit(spec, done, weights, pick.channel, pick.y, pick.x);
    const [, height, width] = out.shape as [number, number, number];
    const recorded = out.data[(pick.channel * height + pick.y) * width + pick.x]!;
    const k = calc.kernel;
    const input: L[] = [];
    const [, inHeight, inWidth] = done.input.shape as [number, number, number];
    calc.maps.forEach((map, local) => {
      const terms = calc.terms.slice(local * k * k, (local + 1) * k * k);
      // Each value under the filter opens the calculation that made it, a step earlier.
      const pieces: Piece<Z>[] = [
        `window of input map ${map + 1}, rows ${calc.window.y + 1} to ${calc.window.y + k}, columns ${calc.window.x + 1} to ${calc.window.x + k} = [`,
      ];
      for (let row = 0; row < k; row += 1) {
        pieces.push(row ? ', [' : '[');
        for (let column = 0; column < k; column += 1) {
          if (column) pieces.push(', ');
          const iy = calc.window.y + row;
          const ix = calc.window.x + column;
          const value = terms[row * k + column]!.input;
          const inside = iy >= 0 && iy < inHeight && ix >= 0 && ix < inWidth;
          pieces.push(
            inside && scope.step > 0
              ? {
                  text: num(value),
                  open: unitScope(scope.step - 1, { channel: map, y: iy, x: ix }),
                }
              : num(value),
          );
        }
        pieces.push(']');
      }
      pieces.push(']');
      input.push(
        first(...pieces),
        first(
          `filter ${pick.channel + 1} on map ${map + 1} = [${Array.from({ length: k }, (_, row) => list(terms.slice(row * k, (row + 1) * k).map((entry) => entry.weight))).join(', ')}]`,
        ),
      );
    });
    if (calc.bias !== null) input.push(first(`b = ${num(calc.bias)}`));
    const { steps } = weightedSteps(
      calc.terms.map((entry) => entry.input),
      calc.terms.map((entry) => entry.weight),
      calc.bias,
      'window',
      'filter',
    );
    const activation = activationLines(calc.activation, calc.z, calc.output);
    if (activation)
      steps.push(step('Activation', activation.lines, activation.why, activation.formula));
    built = {
      input,
      steps,
      output: [first(`y = ${num(calc.output)}`), ...recordedLines(calc.output, recorded, silenced)],
    };
  } else if (layer.kind === 'dense' && done.input) {
    const position = done.sequence ? pick.y : 0;
    const calc = denseUnit(spec, done, weights, pick.channel, position);
    const width = done.sequence ? out.shape[1]! : out.data.length;
    const recorded = out.data[position * width + pick.channel]!;
    const inputs = calc.terms.map((entry) => entry.input);
    const rowWeights = calc.terms.map((entry) => entry.weight);
    const name = labels?.[pick.channel] ?? `unit ${pick.channel + 1}`;
    const before = context.steps[scope.step - 1];
    const input: L[] = [
      first(
        'x = ',
        ...vector<Z>(
          inputs,
          before
            ? (i) => ({ open: unitScope(scope.step - 1, flatPick(before, i, position)) })
            : undefined,
        ),
      ),
      first(`${calc.distance ? 'c' : 'w'}(${name}) = ${list(rowWeights)}`),
      ...(calc.bias !== null ? [first(`b = ${num(calc.bias)}`)] : []),
    ];
    if (calc.distance) {
      const differences = inputs.map((value, i) => (value - rowWeights[i]!) ** 2);
      const steps = [
        step(
          'Square each difference',
          [
            first(each(inputs, (value, i) => `(${num(value)} − ${term(rowWeights[i]!)})²`)),
            result(list(differences)),
          ],
          `How far each input is from ${name}’s stored pattern.`,
          '(xᵢ − cᵢ)²',
        ),
        step(
          'Add them up',
          [first(sum(differences)), result(`y = ${num(total(differences))}`)],
          'The total distance: the smaller, the closer the input is to the pattern.',
          'y = Σᵢ (xᵢ − cᵢ)²',
        ),
      ];
      built = {
        input,
        steps,
        output: [first(`y = ${num(calc.sum)}`), ...recordedLines(calc.sum, recorded, silenced)],
      };
    } else {
      const { steps } = weightedSteps(inputs, rowWeights, calc.bias, 'x', `w(${name})`);
      if (calc.activation === 'softmax') {
        const logTotal = recorded > 0 ? calc.z - Math.log(recorded) : null;
        if (logTotal !== null)
          steps.push(
            step(
              'Probability',
              [
                first(`p = e^${num(calc.z)} / (sum of e^z over all ${count(width)} classes)`),
                then(`e^${num(calc.z)} / e^${num(logTotal)}`),
                result(`p = ${num(recorded)}`),
              ],
              'The softmax divides e to this score by the total of e to every class’s score.',
              'p = e^z / Σⱼ e^zⱼ',
            ),
          );
        built = { input, steps, output: [first(`p(${name}) = ${num(recorded)}`)] };
      } else {
        const activation = activationLines(calc.activation, calc.z, calc.output);
        if (activation)
          steps.push(step('Activation', activation.lines, activation.why, activation.formula));
        built = {
          input,
          steps,
          output: [
            first(`y = ${num(calc.output)}`),
            ...recordedLines(calc.output, recorded, silenced),
          ],
        };
      }
    }
  } else if (layer.kind === 'pool' && done.input) {
    const calc = poolUnit(spec, done, weights, pick.channel, pick.y, pick.x);
    const [, height, width] = out.shape as [number, number, number];
    const recorded = out.data[(pick.channel * height + pick.y) * width + pick.x]!;
    const values = calc.values.map((entry) => entry.value);
    // Each value in the window opens the calculation that made it, a step earlier.
    const pieces: Piece<Z>[] = [
      `window of map ${pick.channel + 1}, rows ${calc.window.y + 1} to ${calc.window.y + calc.size}, columns ${calc.window.x + 1} to ${calc.window.x + calc.size} = [`,
    ];
    calc.values.forEach((entry, at) => {
      if (at) pieces.push(', ');
      const iy = calc.window.y + Math.floor(at / calc.size);
      const ix = calc.window.x + (at % calc.size);
      pieces.push(
        entry.inside && scope.step > 0
          ? {
              text: num(entry.value),
              open: unitScope(scope.step - 1, { channel: pick.channel, y: iy, x: ix }),
            }
          : num(entry.value),
      );
    });
    pieces.push(']');
    const input = [first(...pieces)];
    const steps: S[] = [];
    let z = calc.result;
    // Max pooling looks only at the window's places on the map, not at padding.
    const real = calc.values.filter((entry) => entry.inside).map((entry) => entry.value);
    if (calc.op === 'max')
      steps.push(
        step(
          'Take the largest',
          [
            first(`max(${real.map((value) => num(value)).join(', ')})`),
            result(`y = ${num(calc.result)}`),
          ],
          'Max pooling keeps the strongest response in the window.',
          'y = max(window)',
        ),
      );
    else if (calc.op === 'average')
      steps.push(
        step(
          'Average',
          [
            first(`(${sum(values)}) / ${values.length}`),
            then(`${num(total(values))} / ${values.length}`),
            result(`y = ${num(calc.result)}`),
          ],
          'Average pooling takes the mean of the window.',
          'y = Σ window / n',
        ),
      );
    else {
      z = calc.result * calc.coef! + calc.bias!;
      steps.push(
        step(
          'Add up the window',
          [first(sum(values)), result(`s = ${num(calc.result)}`)],
          'Subsampling first adds up the window.',
          's = Σ window',
        ),
        step(
          'Scale and shift',
          [
            first(`${term(calc.coef!)} × ${term(calc.result)} + ${term(calc.bias!)}`),
            result(`z = ${num(z)}`),
          ],
          'Then it multiplies by the map’s trained coefficient β and adds its trained bias.',
          'z = β × s + b',
        ),
      );
    }
    const activation = activationLines(calc.activation, z, calc.output);
    if (activation)
      steps.push(step('Activation', activation.lines, activation.why, activation.formula));
    built = {
      input,
      steps,
      output: [first(`y = ${num(calc.output)}`), ...recordedLines(calc.output, recorded, silenced)],
    };
  } else if (layer.kind === 'norm' && done.input) {
    built = normUnitCalc(context, done, pick);
  } else if (layer.kind === 'global-pool' && done.input) {
    const [, height, width] = done.input.shape as [number, number, number];
    const plane = height * width;
    const values = done.input.data.subarray(pick.channel * plane, (pick.channel + 1) * plane);
    const mean = total(values) / plane;
    built = {
      input: [first(`map ${pick.channel + 1} = ${list(values)}`)],
      steps: [
        step(
          'Average the map',
          [
            first(`(${sum(values)}) / ${plane}`),
            then(`${num(total(values))} / ${plane}`),
            result(`y = ${num(mean)}`),
          ],
          `The mean of all ${count(plane)} values of map ${pick.channel + 1}.`,
          'y = Σ map / n',
        ),
      ],
      output: [first(`y = ${num(mean)}`), ...recordedLines(mean, out.data[pick.channel]!, false)],
    };
  } else if (layer.kind === 'residual') {
    built = residualUnit(context, scope.step, pick);
  } else if (layer.kind === 'embedding') {
    built = embeddingUnit(done, pick, layer.positions?.kind === 'sinusoidal');
  } else if (layer.kind === 'recurrent' && done.input) {
    built = recurrentUnit(context, scope.step, pick);
  } else if (layer.kind === 'transformer') {
    built = stackUnit(context, scope.step, pick);
  }
  if (!built) return null;
  return {
    calc: { input: built.input, steps: built.steps, output: built.output },
    lights: built.steps.map(() => here),
  };
}

function normUnitCalc(
  context: NetContext,
  done: PassStep,
  pick: UnitPick,
): { input: L[]; steps: S[]; output: L[] } {
  const { spec, weights } = context;
  const layer = spec.layers[done.layer]!;
  if (layer.kind !== 'norm') throw new Error('Not a norm layer');
  const input = done.input!;
  const maps = input.shape.length === 3 && !done.sequence;
  let channel: number;
  let index: number;
  let at: number;
  if (maps) {
    const [, height, width] = input.shape as [number, number, number];
    channel = pick.channel;
    index = pick.y * width + pick.x;
    at = (channel * height + pick.y) * width + pick.x;
  } else if (done.sequence) {
    const width = input.shape[1]!;
    channel = pick.y;
    index = pick.channel;
    at = pick.y * width + pick.channel;
  } else {
    channel = 0;
    index = pick.channel;
    at = pick.channel;
  }
  const calc = normUnit(spec, done, weights, channel, index);
  const recorded = done.output.data[at]!;
  if (calc.op === 'local-response') {
    const squares = calc.neighbours.map((entry) => entry.value ** 2);
    const S = total(squares);
    const { k, alpha, beta } = LOCAL_RESPONSE;
    return {
      input: [
        first(`x = ${num(calc.input)}`),
        first(
          `same place in maps ${calc.neighbours.map((entry) => entry.map + 1).join(', ')} = ${list(calc.neighbours.map((entry) => entry.value))}`,
        ),
      ],
      steps: [
        step(
          'Add up the squares',
          [
            first(calc.neighbours.map((entry) => `${term(entry.value)}²`).join(' + ')),
            result(`S = ${num(S)}`),
          ],
          'The activity at this place in the neighbouring maps.',
          'S = Σ neighbours²',
        ),
        step(
          'Divide',
          [
            first(`${num(calc.input)} / (${k} + ${num(alpha)} × ${num(S)})^${beta}`),
            then(`${num(calc.input)} / ${num((k + alpha * S) ** beta)}`),
            result(`y = ${num(calc.output)}`),
          ],
          'Strong neighbours make the value smaller, so maps compete.',
          'y = x / (k + α S)^β',
        ),
      ],
      output: [first(`y = ${num(calc.output)}`), ...recordedLines(calc.output, recorded, false)],
    };
  }
  const group =
    layer.op === 'batch'
      ? input.data.subarray(
          channel * (input.data.length / input.shape[0]!),
          (channel + 1) * (input.data.length / input.shape[0]!),
        )
      : input.data.subarray(
          channel * input.shape[input.shape.length - 1]!,
          (channel + 1) * input.shape[input.shape.length - 1]!,
        );
  const n = group.length;
  const mean = calc.mean ?? 0;
  const variance = calc.variance ?? 0;
  const normalized = n > 1 ? (calc.input - mean) / Math.sqrt(variance + NORM_EPSILON) : calc.input;
  const z = normalized * calc.scale! + calc.shift!;
  const steps: S[] = [
    step(
      'Average the group',
      [first(`(${sum(group)}) / ${n}`), result(`mean = ${num(mean)}`)],
      layer.op === 'batch'
        ? `The mean of map ${channel + 1} over its ${count(n)} places.`
        : `The mean of the ${count(n)} numbers at this position.`,
      'mean = Σ x / n',
    ),
    step(
      'Average the squared differences',
      [
        first(`(${Array.from(group, (value) => `${term(value - mean)}²`).join(' + ')}) / ${n}`),
        result(`variance = ${num(variance)}`),
      ],
      'How spread out the group is.',
      'variance = Σ (x − mean)² / n',
    ),
    step(
      'Normalize this value',
      [
        first(`(${num(calc.input)} − ${term(mean)}) / √(${num(variance)} + ${num(NORM_EPSILON)})`),
        result(`x̂ = ${num(normalized)}`),
      ],
      'The value moved to mean 0 and variance 1.',
      'x̂ = (x − mean) / √(variance + ε)',
    ),
    step(
      'Scale and shift',
      [
        first(`${term(normalized)} × ${term(calc.scale!)} + ${term(calc.shift!)}`),
        result(`z = ${num(z)}`),
      ],
      'The trained scale γ and shift β for this feature.',
      'z = x̂ × γ + β',
    ),
  ];
  const activation = activationLines(layer.activation, z, calc.output);
  if (activation)
    steps.push(step('Activation', activation.lines, activation.why, activation.formula));
  return {
    input: [first(`x = ${num(calc.input)}`), first(`group = ${list(group)}`)],
    steps,
    output: [first(`y = ${num(calc.output)}`), ...recordedLines(calc.output, recorded, false)],
  };
}

function embeddingUnit(
  done: PassStep,
  pick: UnitPick,
  sinusoidal: boolean,
): { input: L[]; steps: S[]; output: L[] } {
  const [positions, width] = done.output.shape as [number, number];
  const position = Math.min(pick.y, positions - 1);
  const row = done.output.data.subarray(position * width, (position + 1) * width);
  const word = positionName(done, position);
  if (!sinusoidal) {
    return {
      input: [first(`token ${word}`)],
      steps: [
        step(
          'Look up its row',
          [first(`E[${word}]`), result(list(row))],
          `${word} picks its row of the embedding table: ${count(width)} numbers that stand for it.`,
          'x = E[token]',
        ),
      ],
      output: [first(`x(${word}) = ${list(row)}`)],
    };
  }
  const waves = sinusoids(positions, width).subarray(position * width, (position + 1) * width);
  const table = Float32Array.from(row, (value, i) => value - waves[i]!);
  return {
    input: [first(`token ${word} at position ${position + 1}`)],
    steps: [
      step(
        'Look up its row',
        [first(`E[${word}]`), result(list(table))],
        `${word} picks its row of the embedding table.`,
        'e = E[token]',
      ),
      step(
        'Position waves',
        [
          first(
            each(
              waves,
              (_, i) =>
                `${i % 2 === 0 ? 'sin' : 'cos'}(${position} / 10000^(${2 * Math.floor(i / 2)}/${width}))`,
            ),
          ),
          result(list(waves)),
        ],
        'Sines and cosines of the position at many wavelengths tell the layers where the token is.',
        'P(t, 2i) = sin(t / 10000^(2i/d)),  P(t, 2i + 1) = cos(t / 10000^(2i/d))',
      ),
      step(
        'Add them',
        [first(pairs(table, waves, '+')), result(list(row))],
        'The token’s row plus the position’s waves.',
        'x = e + P(t)',
      ),
    ],
    output: [first(`x(${word}) = ${list(row)}`)],
  };
}

function recurrentUnit(
  context: NetContext,
  index: number,
  pick: UnitPick,
): { input: L[]; steps: S[]; output: L[] } | null {
  const { spec, weights } = context;
  const done = context.steps[index]!;
  const layer = spec.layers[done.layer]!;
  if (layer.kind !== 'recurrent' || !done.input || !done.gates) return null;
  const name = moduleNames(spec)[done.layer]!;
  const part = done.part ?? 0;
  const units = layer.units;
  const [positions, inputs] = done.input.shape as [number, number];
  const position = Math.min(pick.y, positions - 1);
  const unit = Math.min(pick.channel, units - 1);
  const x = done.input.data.subarray(position * inputs, (position + 1) * inputs);
  // The state before this position: the previous output, or where the layer started.
  let previous: Float32Array;
  let previousCell: number | null;
  let from: string;
  if (position > 0) {
    previous = done.output.data.subarray((position - 1) * units, position * units);
    previousCell = done.gates.cells ? done.gates.cells[(position - 1) * units + unit]! : null;
    from = positionName(done, position - 1);
  } else if (done.gates.startedFrom) {
    const source = context.steps.find(
      (entry) => spec.layers[entry.layer]?.name === done.gates!.startedFrom && entry.part === part,
    );
    const rows = source ? source.output.shape[0]! : 0;
    previous = source
      ? source.output.data.subarray((rows - 1) * units, rows * units)
      : new Float32Array(units);
    previousCell = source?.gates?.cells ? source.gates.cells[(rows - 1) * units + unit]! : null;
    from = `the ${done.gates.startedFrom}’s last state`;
  } else {
    previous = new Float32Array(units);
    previousCell = layer.cell === 'lstm' ? 0 : null;
    from = 'zero, at the start';
  }
  const gateCount = { lstm: 4, gru: 3, simple: 1 }[layer.cell];
  const gateNames =
    layer.cell === 'lstm' ? ['i', 'f', 'g', 'o'] : layer.cell === 'gru' ? ['r', 'z', 'n'] : ['h'];
  const word = positionName(done, position);
  const steps: S[] = [];
  const pre: number[] = [];
  const recurrentPart: number[] = [];
  for (let gate = 0; gate < gateCount; gate += 1) {
    const row = gate * units + unit;
    const wi = weights.row(`${name}.weight_ih_l${part}`, row);
    const wh = weights.row(`${name}.weight_hh_l${part}`, row);
    const bi = weights.values(`${name}.bias_ih_l${part}`)[row]!;
    const bh = weights.values(`${name}.bias_hh_l${part}`)[row]!;
    const inputSum = total(Array.from(x, (value, i) => value * wi[i]!)) + bi;
    const stateSum = total(Array.from(previous, (value, i) => value * wh[i]!)) + bh;
    pre.push(inputSum);
    recurrentPart.push(stateSum);
    const gname = gateNames[gate]!;
    const isNew = layer.cell === 'gru' && gname === 'n';
    steps.push(
      step(
        `Gate ${gname}: weighted sums`,
        [
          first(
            `x(${word}) · W${gname}: ${Array.from(x, (value, i) => `${term(value)} × ${term(wi[i]!)}`).join(' + ')} + ${term(bi)}`,
          ),
          result(`${num(inputSum)}`),
          first(
            `h(${from}) · U${gname}: ${Array.from(previous, (value, i) => `${term(value)} × ${term(wh[i]!)}`).join(' + ')} + ${term(bh)}`,
          ),
          result(`${num(stateSum)}`),
        ],
        `Gate ${gname} of unit ${unit + 1} adds a weighted sum of ${word}’s numbers and one of the units’ previous output.`,
        isNew
          ? `n = tanh(Wn x + bn + r × (Un h + bn′))`
          : `${gname} = act(W${gname} x + b + U${gname} h + b′)`,
      ),
    );
  }
  const sigmoid = (value: number) => 1 / (1 + Math.exp(-value));
  const output = done.output.data[position * units + unit]!;
  let computed: number;
  if (layer.cell === 'lstm') {
    const [i, f, g, o] = [
      sigmoid(pre[0]! + recurrentPart[0]!),
      sigmoid(pre[1]! + recurrentPart[1]!),
      Math.tanh(pre[2]! + recurrentPart[2]!),
      sigmoid(pre[3]! + recurrentPart[3]!),
    ];
    const c = f * (previousCell ?? 0) + i * g;
    computed = o * Math.tanh(c);
    steps.push(
      step(
        'Squash the gates',
        [
          first(`i = sigmoid(${num(pre[0]!)} + ${term(recurrentPart[0]!)}) = ${num(i)}`),
          first(`f = sigmoid(${num(pre[1]!)} + ${term(recurrentPart[1]!)}) = ${num(f)}`),
          first(`g = tanh(${num(pre[2]!)} + ${term(recurrentPart[2]!)}) = ${num(g)}`),
          first(`o = sigmoid(${num(pre[3]!)} + ${term(recurrentPart[3]!)}) = ${num(o)}`),
        ],
        'i says how much of the new candidate g to add, f how much of the old memory to keep, and o how much of the memory to let out.',
        'i, f, o = sigmoid(sum),  g = tanh(sum)',
      ),
      step(
        'Update the memory',
        [
          first(`c = ${num(f)} × ${term(previousCell ?? 0)} + ${num(i)} × ${term(g)}`),
          result(`c = ${num(c)}`),
        ],
        `The old memory, from ${from}, partly kept, plus the part of the candidate let in.`,
        'c = f × c(t − 1) + i × g',
      ),
      step(
        'Output',
        [first(`h = ${num(o)} × tanh(${num(c)})`), result(`h = ${num(o * Math.tanh(c))}`)],
        'What the unit outputs and passes on to the next word.',
        'h = o × tanh(c)',
      ),
    );
  } else if (layer.cell === 'gru') {
    const r = sigmoid(pre[0]! + recurrentPart[0]!);
    const z = sigmoid(pre[1]! + recurrentPart[1]!);
    const n = Math.tanh(pre[2]! + r * recurrentPart[2]!);
    const h = (1 - z) * n + z * previous[unit]!;
    computed = h;
    steps.push(
      step(
        'Squash the gates',
        [
          first(`r = sigmoid(${num(pre[0]!)} + ${term(recurrentPart[0]!)}) = ${num(r)}`),
          first(`z = sigmoid(${num(pre[1]!)} + ${term(recurrentPart[1]!)}) = ${num(z)}`),
          first(`n = tanh(${num(pre[2]!)} + ${num(r)} × ${term(recurrentPart[2]!)}) = ${num(n)}`),
        ],
        'r says how much of the previous output the candidate n reads; z how much of the previous output to keep.',
        'r, z = sigmoid(sum),  n = tanh(Wn x + r × Un h)',
      ),
      step(
        'Mix',
        [
          first(`(1 − ${num(z)}) × ${term(n)} + ${num(z)} × ${term(previous[unit]!)}`),
          result(`h = ${num(h)}`),
        ],
        'The new output mixes the candidate and the previous output.',
        'h = (1 − z) × n + z × h(t − 1)',
      ),
    );
  } else {
    const h = Math.tanh(pre[0]! + recurrentPart[0]!);
    computed = h;
    steps.push(
      step(
        'Squash',
        [first(`tanh(${num(pre[0]!)} + ${term(recurrentPart[0]!)})`), result(`h = ${num(h)}`)],
        'tanh squashes the sum into −1 to 1.',
        'h = tanh(sum)',
      ),
    );
  }
  // The numbers read can be opened: x from the step before, h from the word before.
  const reads = index > 0 && context.steps[index - 1]?.sequence;
  return {
    input: [
      first(
        `x(${word}) = `,
        ...vector<Z>(
          x,
          reads
            ? (i) => ({
                open: { kind: 'unit', step: index - 1, pick: { channel: i, y: position, x: 0 } },
              })
            : undefined,
        ),
      ),
      first(
        `h(${from}) = `,
        ...vector<Z>(
          previous,
          position > 0
            ? (j) => ({
                open: { kind: 'unit', step: index, pick: { channel: j, y: position - 1, x: 0 } },
              })
            : undefined,
        ),
      ),
      ...(previousCell !== null ? [first(`c(${from}) = ${num(previousCell)}`)] : []),
    ],
    steps,
    output: [
      first(`h(${word})[${unit + 1}] = ${num(computed)}`),
      ...recordedLines(computed, output, false),
    ],
  };
}

function stackUnit(
  context: NetContext,
  index: number,
  pick: UnitPick,
): { input: L[]; steps: S[]; output: L[] } | null {
  const done = context.steps[index]!;
  const layer = context.spec.layers[done.layer]!;
  if (layer.kind !== 'transformer') return null;
  const position = Math.min(pick.y, done.output.shape[0]! - 1);
  // A post-norm layer ends with a layer norm, and a pre-norm stack's last layer too.
  const stage: NormStage | null =
    layer.norm === 'post' ? 'afterFf' : done.stages['finalNorm'] ? 'finalNorm' : null;
  if (stage) {
    const built = buildTnorm(context, {
      kind: 'tnorm',
      step: index,
      stage,
      index: pick.channel,
      position,
    });
    return built
      ? { input: built.calc.input, steps: built.calc.steps, output: built.calc.output }
      : null;
  }
  const word = positionName(done, position);
  const before = rowOf(done.stages[layer.attends ? 'afterCross' : 'afterSelf'], position);
  const added = rowOf(done.stages['ffOutput'], position);
  const value = rowOf(done.output, position)![pick.channel]!;
  if (!before || !added) return null;
  const i = pick.channel;
  return {
    input: [
      first(`x″(${word})[${i + 1}] = ${num(before[i]!)}`),
      first(`g(${word})[${i + 1}] = `, {
        text: num(added[i]!),
        open: { kind: 'dot', step: index, source: 'ffn2', index: i, key: position, head: 0 },
      }),
    ],
    steps: [
      step(
        'Add',
        [
          first(`${num(before[i]!)} + ${term(added[i]!)}`),
          result(`y = ${num(before[i]! + added[i]!)}`),
        ],
        'The feed-forward output added to the vector carried around it.',
        'y = x″ + g',
      ),
    ],
    output: [
      first(`y(${word})[${i + 1}] = ${num(value)}`),
      ...recordedLines(before[i]! + added[i]!, value, false),
    ],
  };
}

// --- Inside a residual block -------------------------------------------------------------

interface ResidualNumbers {
  prefix: string;
  stride: number;
  input: Tensor;
  /** Each convolution's output before its batch norm, and each stage after it. */
  conv1: Tensor;
  reduced: Tensor;
  conv2: Tensor;
  middle: Tensor;
  conv3: Tensor;
  expanded: Tensor;
  shortcutConv: Tensor | null;
  shortcut: Tensor;
}

const residualCache = new WeakMap<PassStep, ResidualNumbers>();

/** A residual block worked out again from its input, keeping every stage in full. */
function residualNumbers(context: NetContext, index: number): ResidualNumbers | null {
  const { spec, weights } = context;
  const done = context.steps[index];
  if (!done?.input) return null;
  const layer = spec.layers[done.layer]!;
  if (layer.kind !== 'residual') return null;
  const cached = residualCache.get(done);
  if (cached) return cached;
  const block = done.part ?? 0;
  const prefix = `${moduleNames(spec)[done.layer]}.${block}`;
  const stride = block === 0 ? layer.stride : 1;
  const conv = (values: Tensor, key: string, kernel: number, step: number, padding: number) => {
    const shape = weights.tensor(`${prefix}.${key}.weight`).shape;
    const [filters, channels] = shape as [number, number];
    const [, height, width] = values.shape as [number, number, number];
    const all = weights.values(`${prefix}.${key}.weight`);
    const size = channels * kernel * kernel;
    const read = Array.from({ length: channels }, (_, map) => map);
    return convolve({
      input: values,
      maps: Array.from({ length: filters }, () => read),
      kernel,
      stride: step,
      padding,
      outHeight: Math.floor((height + 2 * padding - kernel) / step) + 1,
      outWidth: Math.floor((width + 2 * padding - kernel) / step) + 1,
      weights: (filter) => all.subarray(filter * size, (filter + 1) * size),
      bias: null,
    });
  };
  const norm = (values: Tensor, key: string) =>
    batchNorm(
      values,
      weights.values(`${prefix}.${key}.weight`),
      weights.values(`${prefix}.${key}.bias`),
    );
  const relu = (values: Tensor) => {
    const copy = { shape: values.shape.slice(), data: values.data.slice() };
    activateAll(copy, 'relu');
    return copy;
  };
  const input = done.input;
  const conv1 = conv(input, 'conv1', 1, stride, 0);
  const reduced = relu(norm(conv1, 'bn1'));
  const conv2 = conv(reduced, 'conv2', 3, 1, 1);
  const middle = relu(norm(conv2, 'bn2'));
  const conv3 = conv(middle, 'conv3', 1, 1, 0);
  const expanded = norm(conv3, 'bn3');
  const projection = weights.has(`${prefix}.downsample.0.weight`);
  const shortcutConv = projection ? conv(input, 'downsample.0', 1, stride, 0) : null;
  const shortcut = shortcutConv ? norm(shortcutConv, 'downsample.1') : input;
  const made = {
    prefix,
    stride,
    input,
    conv1,
    reduced,
    conv2,
    middle,
    conv3,
    expanded,
    shortcutConv,
    shortcut,
  };
  residualCache.set(done, made);
  return made;
}

function mapAt(tensor: Tensor, channel: number, y: number, x: number): number {
  const [, height, width] = tensor.shape as [number, number, number];
  return tensor.data[(channel * height + y) * width + x]!;
}

function mapOf(tensor: Tensor, channel: number): Float32Array {
  const plane = tensor.shape[1]! * tensor.shape[2]!;
  return tensor.data.subarray(channel * plane, (channel + 1) * plane);
}

/** A batch norm of one value, over the map it belongs to, step by step. */
function batchNormSteps(
  map: Float32Array,
  value: number,
  gamma: number,
  beta: number,
  mapName: string,
): { steps: S[]; value: number } {
  const n = map.length;
  if (n <= 1) {
    const out = value * gamma + beta;
    return {
      steps: [
        step(
          'Scale and shift',
          [first(`${term(value)} × ${term(gamma)} + ${term(beta)}`), result(`${num(out)}`)],
          'A map of one value has no spread to normalize: only the trained scale γ and shift β apply.',
          'y = x × γ + β',
        ),
      ],
      value: out,
    };
  }
  const mean = total(map) / n;
  const variance = total(Array.from(map, (entry) => (entry - mean) ** 2)) / n;
  const normalized = (value - mean) / Math.sqrt(variance + NORM_EPSILON);
  const out = normalized * gamma + beta;
  return {
    steps: [
      step(
        'Average the map',
        () => [first(`(${sum(map)}) / ${n}`), result(`mean = ${num(mean)}`)],
        `Batch norm reads all ${count(n)} values of ${mapName}.`,
        'mean = Σ x / n',
      ),
      step(
        'Variance of the map',
        () => [
          first(`(${Array.from(map, (entry) => `${term(entry - mean)}²`).join(' + ')}) / ${n}`),
          result(`variance = ${num(variance)}`),
        ],
        'How spread out the map’s values are.',
        'variance = Σ (x − mean)² / n',
      ),
      step(
        'Normalize',
        [
          first(`(${num(value)} − ${term(mean)}) / √(${num(variance)} + ${num(NORM_EPSILON)})`),
          result(`x̂ = ${num(normalized)}`),
        ],
        'The value moved to where it would be if the map had mean 0 and variance 1.',
        'x̂ = (x − mean) / √(variance + ε)',
      ),
      step(
        'Scale and shift',
        [first(`${term(normalized)} × ${term(gamma)} + ${term(beta)}`), result(`${num(out)}`)],
        'The map’s trained scale γ and shift β.',
        'y = x̂ × γ + β',
      ),
    ],
    value: out,
  };
}

function reluStep(z: number, name: string): S {
  return step(
    'ReLU',
    [first(`max(0, ${num(z)})`), result(`${name} = ${num(Math.max(0, z))}`)],
    'Negative values become 0.',
    'relu(z) = max(0, z)',
  );
}

/** The block's output: its branch plus its shortcut, through a ReLU. */
function residualUnit(
  context: NetContext,
  index: number,
  pick: UnitPick,
): { input: L[]; steps: S[]; output: L[] } | null {
  const done = context.steps[index]!;
  const numbers = residualNumbers(context, index);
  if (!numbers) return null;
  const { channel, y, x } = pick;
  const branch = mapAt(numbers.expanded, channel, y, x);
  const shortcut = mapAt(numbers.shortcut, channel, y, x);
  const summed = branch + shortcut;
  const output = mapAt(done.output, channel, y, x);
  const res = (stage: ResStage): Z => ({ kind: 'res', step: index, stage, channel, y, x });
  const shortcutPiece: Piece<Z> = numbers.shortcutConv
    ? { text: num(shortcut), open: res('shortcut') }
    : index > 0
      ? { text: num(shortcut), open: { kind: 'unit', step: index - 1, pick: { channel, y, x } } }
      : num(shortcut);
  return {
    input: [
      first('F(x) = ', { text: num(branch), open: res('expanded') }),
      first(numbers.shortcutConv ? 'shortcut(x) = ' : 'shortcut(x) = x = ', shortcutPiece),
    ],
    steps: [
      step(
        'Add the shortcut',
        [first(`${num(branch)} + ${term(shortcut)}`), result(`z = ${num(summed)}`)],
        `The branch’s output plus the block’s input carried around it${numbers.shortcutConv ? ', resized by a 1 × 1 convolution' : ''}. Click a number in the input to open it.`,
        'z = F(x) + shortcut(x)',
      ),
      reluStep(summed, 'y'),
    ],
    output: [
      first(`y = ${num(output)}`),
      ...recordedLines(Math.max(0, summed), output, done.silenced.includes(channel)),
    ],
  };
}

const RES_NAMES: Record<ResStage, string> = {
  reduced: '1 × 1 reduce',
  middle: '3 × 3',
  expanded: '1 × 1 expand',
  shortcut: 'Shortcut',
};

function buildRes(context: NetContext, scope: Extract<NetScope, { kind: 'res' }>): NetBuilt | null {
  const { weights } = context;
  const done = context.steps[scope.step];
  const numbers = residualNumbers(context, scope.step);
  if (!done || !numbers) return null;
  const here: NetworkFocus['lit'] = [{ layer: done.layer, part: done.part }];
  const { channel, y, x } = scope;
  const prefix = numbers.prefix;
  const res = (stage: ResStage, c: number, row: number, column: number): Z => ({
    kind: 'res',
    step: scope.step,
    stage,
    channel: c,
    y: row,
    x: column,
  });
  // What the convolution reads and the tensor it writes, by stage.
  const plan = {
    reduced: {
      source: numbers.input,
      key: 'conv1',
      bn: 'bn1',
      kernel: 1,
      stride: numbers.stride,
      padding: 0,
      conv: numbers.conv1,
      out: numbers.reduced,
      relu: true,
    },
    middle: {
      source: numbers.reduced,
      key: 'conv2',
      bn: 'bn2',
      kernel: 3,
      stride: 1,
      padding: 1,
      conv: numbers.conv2,
      out: numbers.middle,
      relu: true,
    },
    expanded: {
      source: numbers.middle,
      key: 'conv3',
      bn: 'bn3',
      kernel: 1,
      stride: 1,
      padding: 0,
      conv: numbers.conv3,
      out: numbers.expanded,
      relu: false,
    },
    shortcut: {
      source: numbers.input,
      key: 'downsample.0',
      bn: 'downsample.1',
      kernel: 1,
      stride: numbers.stride,
      padding: 0,
      conv: numbers.shortcutConv,
      out: numbers.shortcut,
      relu: false,
    },
  }[scope.stage];
  if (!plan.conv) return null;
  const source = plan.source;
  const [channels, height, width] = source.shape as [number, number, number];
  const k = plan.kernel;
  const filter = weights
    .values(`${prefix}.${plan.key}.weight`)
    .subarray(channel * channels * k * k, (channel + 1) * channels * k * k);
  // Every value under the filter, map by map; places off the edge read 0.
  const top = y * plan.stride - plan.padding;
  const left = x * plan.stride - plan.padding;
  const inputs: number[] = [];
  const kernelWeights: number[] = [];
  const input: L[] = [];
  const opens = (c: number, row: number, column: number): Z | null => {
    if (scope.stage === 'middle') return res('reduced', c, row, column);
    if (scope.stage === 'expanded') return res('middle', c, row, column);
    return scope.step > 0
      ? { kind: 'unit', step: scope.step - 1, pick: { channel: c, y: row, x: column } }
      : null;
  };
  for (let c = 0; c < channels; c += 1) {
    const pieces: Piece<Z>[] = [`map ${c + 1}: [`];
    for (let i = 0; i < k; i += 1) {
      if (k > 1) pieces.push(i ? ', [' : '[');
      for (let j = 0; j < k; j += 1) {
        const row = top + i;
        const column = left + j;
        const inside = row >= 0 && row < height && column >= 0 && column < width;
        const value = inside ? mapAt(source, c, row, column) : 0;
        inputs.push(value);
        kernelWeights.push(filter[(c * k + i) * k + j]!);
        if (j) pieces.push(', ');
        const target = inside ? opens(c, row, column) : null;
        pieces.push(target ? { text: num(value), open: target } : num(value));
      }
      if (k > 1) pieces.push(']');
    }
    pieces.push(']');
    input.push(first(...pieces));
  }
  const sourceName =
    scope.stage === 'middle'
      ? '1 × 1 reduce'
      : scope.stage === 'expanded'
        ? '3 × 3'
        : 'block input';
  const { steps, value: z } = weightedSteps(
    inputs,
    kernelWeights,
    null,
    sourceName,
    `filter ${channel + 1}`,
  );
  const gamma = weights.values(`${prefix}.${plan.bn}.weight`)[channel]!;
  const beta = weights.values(`${prefix}.${plan.bn}.bias`)[channel]!;
  const normed = batchNormSteps(
    mapOf(plan.conv, channel),
    z,
    gamma,
    beta,
    `map ${channel + 1} of the convolution’s output`,
  );
  steps.push(...normed.steps);
  let value = normed.value;
  if (plan.relu) {
    steps.push(reluStep(value, 'y'));
    value = Math.max(0, value);
  }
  const recorded = mapAt(plan.out, channel, y, x);
  return {
    calc: {
      input: [
        first(
          `${k} × ${k} window of the ${sourceName} at row ${y + 1}, column ${x + 1}${plan.stride > 1 ? `, stride ${plan.stride}` : ''}:`,
        ),
        ...input,
        first(`filter ${channel + 1} = ${list(kernelWeights)}`),
      ],
      steps,
      output: [
        first(`${RES_NAMES[scope.stage]}, map ${channel + 1} = ${num(value)}`),
        ...recordedLines(value, recorded, false),
      ],
    },
    lights: steps.map(() => here),
  };
}

// --- Names and dispatch ------------------------------------------------------------------

export function netScopeName(
  scope: NetScope,
  context: { plan: PlannedStep[]; steps: PassStep[]; labels: readonly string[] | null },
): string {
  switch (scope.kind) {
    case 'model':
      return 'Network';
    case 'layer':
      return context.plan[scope.step]?.title ?? 'Layer';
    case 'attention':
      return scope.which === 'self' ? 'Self-attention' : 'Cross-attention';
    case 'dot': {
      const names: Record<string, string> = {
        ffn1: 'Hidden unit',
        ffn2: 'Output number',
        q: 'Query number',
        k: 'Key number',
        v: 'Value number',
        out: 'Output number',
        score: 'Score',
        mix: 'Mixed number',
      };
      const part = scope.source.includes('.') ? scope.source.split('.')[1]! : scope.source;
      return part === 'score'
        ? `Score, head ${scope.head + 1}`
        : `${names[part] ?? 'Number'} ${scope.index + 1}`;
    }
    case 'tnorm':
      return `Norm number ${scope.index + 1}`;
    case 'res':
      return `${RES_NAMES[scope.stage]}, map ${scope.channel + 1}, row ${scope.y + 1}, column ${scope.x + 1}`;
    case 'unit': {
      const done = context.steps[scope.step];
      const { pick } = scope;
      if (!done) return 'Value';
      if (done.output.shape.length === 3 && !done.sequence)
        return `Map ${pick.channel + 1}, row ${pick.y + 1}, column ${pick.x + 1}`;
      if (done.sequence) return `${positionName(done, pick.y)} number ${pick.channel + 1}`;
      const last =
        context.steps.length === context.plan.length && scope.step === context.plan.length - 1;
      return (last ? context.labels?.[pick.channel] : null) ?? `Unit ${pick.channel + 1}`;
    }
  }
}

/** What stays on screen for a part: the layer and the one it reads from. */
export function netScopeKeep(scope: NetScope, steps: PassStep[]): NetworkFocus['keep'] | null {
  if (scope.kind === 'model') return null;
  const done = steps[scope.step];
  if (!done) return null;
  const keep: NetworkFocus['keep'] = [{ layer: done.layer, part: done.part }];
  const before = steps[scope.step - 1];
  if (before && (before.layer !== done.layer || before.part !== done.part))
    keep.unshift({ layer: before.layer, part: before.part });
  return keep;
}

export function buildNetScope(scope: NetScope, context: NetContext): NetBuilt | null {
  switch (scope.kind) {
    case 'model':
      return buildModel(context);
    case 'layer':
      return buildLayer(context, scope.step);
    case 'unit':
      return buildUnit(context, scope);
    case 'attention':
      return buildAttention(context, scope.step, scope.which);
    case 'dot':
      return buildDot(context, scope);
    case 'tnorm':
      return buildTnorm(context, scope);
    case 'res':
      return buildRes(context, scope);
  }
}
