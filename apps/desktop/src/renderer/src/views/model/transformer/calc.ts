import type { FocusPart } from '@trainloss/viz';
import {
  agrees,
  count,
  dot,
  each,
  list,
  num,
  pairs,
  products,
  sum,
  term,
  total,
  vector,
  type Calc,
  type Line,
  type Piece,
  type Step,
} from '../calc/plain';
import { percent, type InferenceTrace } from '../inference';
import {
  needKey,
  type AttentionDetail,
  type EmbeddingDetail,
  type LayerDetail,
  type Matrix,
  type MlpDetail,
  type Need,
  type NormDetail,
  type NormRole,
  type OutputDetail,
  type WeightSlice,
  type Loaded,
} from './detail';
import { quote, tokenName, vizRole, type Scope } from './scopes';

/**
 * The plain calculations of each part of a transformer, from the numbers the engine
 * recorded. Every vector is written out in full. A number that is a weighted sum opens
 * into its own calculation, which writes every product of that sum.
 */

type Z = Scope;
type L = Line<Z>;
type S = Step<Z>;

/** A line that starts a step, one that continues it with "=", and its result, "=>". */
const first = (...pieces: Piece<Z>[]): L => ({ lead: '', pieces });
const then = (...pieces: Piece<Z>[]): L => ({ lead: '=', pieces });
const result = (...pieces: Piece<Z>[]): L => ({ lead: '=>', pieces });

/** A part's calculation and, per step, what that step lights in the 3D view. */
export interface Built {
  calc: Calc<Z>;
  lights: FocusPart[][];
}

export interface BuildContext {
  trace: InferenceTrace;
  /** The token whose numbers are followed. */
  position: number;
  vocab: number;
  intermediate: number;
  positions: 'learned' | 'rotary' | 'none';
  /** The step the whole-model view is at. */
  modelStep: number;
  loaded: Loaded;
  /**
   * The loss of the weights on what they were trained to predict: the probability each
   * gave to the right token. Encoders were trained to fill in hidden tokens.
   */
  loss?: { terms: number[]; value: number; task: 'next' | 'hidden' } | null;
  /**
   * What the model would predict at the followed token if it stopped at each point of the
   * stream (0 the embedding, n the output of layer n), and the token it should predict.
   */
  readout?: {
    probs: ArrayLike<number>[];
    target: number | null;
    /** Whether the output reads the stream through a norm, and through a projection. */
    norm: boolean;
    project: boolean;
  } | null;
  /** The training step of the weights, and the next token the weights at its end give. */
  training?: { step: number; last: number; next: { id: number; prob: number } | null } | null;
}

/** How many of the likeliest tokens a read-out of the stream lists. */
const READOUT_SHOWN = 5;

const SUBSCRIPT = '₀₁₂₃₄₅₆₇₈₉';

/** A number written in subscript digits, for h₀, h₁ and so on. */
export function sub(value: number): string {
  return Array.from(String(value), (digit) => SUBSCRIPT[Number(digit)] ?? digit).join('');
}

function get<T>(context: BuildContext, need: Need): T | undefined {
  return context.loaded.get(needKey(context.trace, need)) as T | undefined;
}

const READING: L[] = [first('Reading the numbers from the engine…')];

function step(
  title: string,
  lines: L[],
  why: string,
  formula: string,
  open?: { target: Z; label: string },
): S {
  return open ? { title, lines, why, formula, open } : { title, lines, why, formula };
}

function mismatch(matches: boolean, dtype?: string): string | null {
  if (matches) return null;
  return `Recomputing these numbers does not give exactly what the model computed${
    dtype && dtype !== 'float32' ? ` (it rounds every step to ${dtype})` : ''
  }.`;
}

/** A model-level name for the stream after `layers` layers: h₀, h₁, … */
function h(layers: number): string {
  return `h${sub(layers)}`;
}

// --- The whole model -------------------------------------------------------------------

/** The group the whole model's layer steps share, listed as one row. */
export const LAYERS_GROUP = 'Layers';

export function modelStepTitles(trace: InferenceTrace): string[] {
  return [
    'Tokens',
    'Embedding',
    ...Array.from({ length: trace.layerCount }, (_, layer) => `Layer ${layer + 1}`),
    ...(trace.next ? ['Next token'] : []),
  ];
}

function tokenLines(trace: InferenceTrace, text: string): L[] {
  return [
    first(`split(${quote(text)})`),
    then(`[${trace.tokens.map((token) => quote(token.text)).join(', ')}]`),
    result(`IDs = [${trace.tokens.map((token) => token.id).join(', ')}]`),
  ];
}

function embeddingSummary(context: BuildContext, detail: EmbeddingDetail): L[] {
  const names = embeddingNames(detail);
  const terms = names.map((entry) => entry.name).join(' + ');
  const values = names.map((entry) => list(entry.values)).join(' + ');
  const lines: L[] = [];
  if (detail.norm) {
    lines.push(
      first(`${h(0)} = Norm(${terms})`),
      then(`Norm(${values})`),
      then(`Norm(${list(detail.sum)})`),
    );
  } else if (names.length > 1) {
    lines.push(first(`${h(0)} = ${terms}`), then(values));
  } else {
    lines.push(first(`${h(0)} = ${names[0]!.name}`));
  }
  lines.push(result(`${h(0)} = ${list(detail.output)}`));
  return lines;
}

function embeddingNames(detail: EmbeddingDetail): { name: string; values: Float32Array }[] {
  const names: { name: string; values: Float32Array }[] = [];
  for (const part of detail.parts) {
    if (part.name === 'token')
      names.push(
        detail.projected
          ? { name: `Win · E[${part.index}]`, values: detail.projected }
          : { name: `E[${part.index}]`, values: part.row },
      );
    else if (part.name === 'position') names.push({ name: `P[${part.index}]`, values: part.row });
    else names.push({ name: `S[${part.index}]`, values: part.row });
  }
  return names;
}

function layerSummary(detail: LayerDetail): L[] {
  const into = h(detail.layer);
  const out = h(detail.layer + 1);
  if (detail.skipped) return [first(`${out} = ${into}`), result(`${out} = ${list(detail.output)}`)];
  const a = detail.attention!.output;
  const m = detail.mlp!.output;
  switch (detail.style) {
    case 'pre':
      return [
        first(`${out} = ${into} + Attention(Norm(${into})) + MLP(Norm(${into} + attention))`),
        then(`${list(detail.input)} + ${list(a)} + ${list(m)}`),
        result(`${out} = ${list(detail.output)}`),
      ];
    case 'parallel':
      return [
        first(`${out} = ${into} + Attention(Norm₁(${into})) + MLP(Norm₂(${into}))`),
        then(`${list(detail.input)} + ${list(a)} + ${list(m)}`),
        result(`${out} = ${list(detail.output)}`),
      ];
    case 'sandwich':
      return [
        first(`${out} = ${into} + Norm(Attention(${into})) + Norm(MLP(${into} + attention))`),
        then(
          `${list(detail.input)} + ${list(detail.norms.attentionOut!.output)} + ${list(detail.norms.mlpOut!.output)}`,
        ),
        result(`${out} = ${list(detail.output)}`),
      ];
    case 'post':
      return [
        first(`s = Norm(${into} + Attention(${into}))`),
        then(`Norm(${list(detail.input)} + ${list(a)})`),
        then(`${list(detail.mid!)}`),
        first(`${out} = Norm(s + MLP(s))`),
        then(`Norm(${list(detail.mid!)} + ${list(m)})`),
        result(`${out} = ${list(detail.output)}`),
      ];
  }
}

function outputSummary(context: BuildContext, detail: OutputDetail): L[] {
  const { trace } = context;
  const last = h(trace.layerCount);
  const lines: L[] = [];
  lines.push(
    first(`z = W_U · ${detail.norm ? `Norm(${last})` : last}`),
    then(
      `scores for all ${count(detail.vocab)} tokens${
        detail.ids.length < detail.vocab ? `; the ${detail.ids.length} highest` : ''
      }: ${detail.ids
        .map((id, rank) => `${quote(trace.texts.get(id) ?? '')} ${num(detail.logits[rank]!)}`)
        .join(', ')}`,
    ),
    first(`p = e^z / (sum of e^z over all ${count(detail.vocab)} tokens)`),
    then(`e^z / e^${num(detail.logTotal)}`),
    result(
      detail.ids
        .map(
          (id, rank) =>
            `p(${quote(trace.texts.get(id) ?? '')}) = ${percent(Math.exp(detail.logits[rank]! - detail.logTotal))}`,
        )
        .join(', '),
    ),
  );
  return lines;
}

function buildModel(context: BuildContext, text: string): Built {
  const { trace, position } = context;
  const titles = modelStepTitles(trace);
  const current = context.modelStep;
  const token = tokenName(trace, position);
  const steps: S[] = titles.map((title, index) => {
    const isCurrent = index === current;
    if (index === 0)
      return step(
        title,
        tokenLines(trace, text),
        `The tokenizer cuts the text into pieces from its vocabulary of ${count(context.vocab)} tokens and replaces each piece by its row number there. The model only ever sees these numbers. A · stands for a space.`,
        'IDs = the vocabulary row of each piece',
      );
    if (index === 1) {
      const detail = isCurrent
        ? get<EmbeddingDetail>(context, { kind: 'embedding', position })
        : undefined;
      return step(
        title,
        isCurrent
          ? detail
            ? [...embeddingSummary(context, detail), ...readoutLines(context, 0)]
            : READING
          : [],
        `${
          context.positions === 'learned'
            ? 'The token’s ID picks its row of the embedding table, and the position picks a row of the position table. Their sum is the vector every layer reads and adds to.'
            : 'The token’s ID picks its row of the embedding table: the vector every layer reads and adds to. The position is not added here; attention turns its queries and keys by the position instead.'
        }${context.readout ? READ_OUT_WHY : ''}`,
        context.positions === 'learned' ? 'h₀ = E[ID] + P[position]' : 'h₀ = E[ID]',
        { target: { kind: 'embedding' }, label: 'Embedding' },
      );
    }
    const layer = index - 2;
    if (layer < trace.layerCount) {
      const detail = isCurrent
        ? get<LayerDetail>(context, { kind: 'layer', layer, position })
        : undefined;
      const made = step(
        title,
        isCurrent
          ? detail
            ? [...layerSummary(detail), ...readoutLines(context, layer + 1)]
            : READING
          : [],
        `${h(layer)} is the vector for ${token} after the step before. Attention lets it read the tokens before it; the MLP then works on it alone. What each of them produces is added to the vector.${context.readout ? READ_OUT_WHY : ''}`,
        `${h(layer + 1)} = ${h(layer)} + attention + MLP`,
        { target: { kind: 'layer', layer }, label: `Layer ${layer + 1}` },
      );
      const right = context.readout?.target ?? null;
      const chance = right === null ? undefined : context.readout?.probs[layer + 1]?.[right];
      made.group =
        chance === undefined
          ? { name: LAYERS_GROUP, label: String(layer + 1) }
          : {
              name: LAYERS_GROUP,
              label: String(layer + 1),
              value: percent(chance),
              valueName: `p(${quote(trace.texts.get(right!) ?? '')})`,
            };
      return made;
    }
    const detail = isCurrent ? get<OutputDetail>(context, { kind: 'output' }) : undefined;
    return step(
      title,
      isCurrent
        ? detail
          ? [...outputSummary(context, detail), ...trainedLines(context)]
          : READING
        : [],
      `The vector for the last token, ${tokenName(trace, trace.tokens.length - 1)}, gets one score for every token in the vocabulary. A softmax turns the scores into probabilities for the next token.`,
      'p(token) = e^z(token) / Σ e^z',
      { target: { kind: 'output' }, label: 'Next token' },
    );
  });
  const top = trace.next?.[0];
  return {
    calc: {
      input: [first(`text = ${quote(text)}`)],
      steps,
      output: [
        ...(top
          ? [
              first(
                `${trainedLines(context).length ? `at training step ${context.training!.step}: ` : ''}next token = ${quote(trace.texts.get(top.id) ?? '')} (${percent(top.prob)})`,
              ),
              ...trainedLines(context),
            ]
          : []),
        ...(context.loss ? lossLines(context.loss) : []),
      ],
    },
    lights: steps.map(() => []),
  };
}

const READ_OUT_WHY =
  ' Read out through the output, as the last layer’s vector is, it gives what the model would predict if it stopped here; layer by layer that should move toward the right token.';

/** The stream at one point read out through the output, as if the model stopped there. */
function readoutLines(context: BuildContext, state: number): L[] {
  const readout = context.readout;
  const probs = readout?.probs[state];
  if (!readout || !probs) return [];
  const name = (id: number) => quote(context.trace.texts.get(id) ?? '');
  const ids = Array.from({ length: probs.length }, (_, id) => id).sort(
    (a, b) => probs[b]! - probs[a]!,
  );
  const shown = ids.slice(0, READOUT_SHOWN);
  const x = readout.norm ? `Norm(${h(state)})` : h(state);
  const { target } = readout;
  const p = target === null ? null : probs[target]!;
  return [
    first(`if it stopped here: p = softmax(W_U · ${readout.project ? `W_out · ${x}` : x})`),
    then(
      `${shown.length < ids.length ? `the ${shown.length} likeliest of ${ids.length}: ` : ''}${shown
        .map((id) => `${name(id)} ${percent(probs[id]!)}`)
        .join(', ')}`,
    ),
    result(
      p === null
        ? `it would predict ${name(ids[0]!)}`
        : `it would predict ${name(ids[0]!)}; the right token ${name(target!)} gets ${percent(p)}, loss −log ${num(p)} = ${num(-Math.log(p))}`,
    ),
  ];
}

/** Before training ends: what the weights it ended with predict next, to compare. */
function trainedLines(context: BuildContext): L[] {
  const training = context.training;
  if (!training?.next || training.step >= training.last) return [];
  const { id, prob } = training.next;
  return [
    first(
      `fully trained (step ${training.last}): next token = ${quote(context.trace.texts.get(id) ?? '')} (${percent(prob)})`,
    ),
  ];
}

/** The loss written out: each right token's −log p, then their average. */
function lossLines(loss: NonNullable<BuildContext['loss']>): L[] {
  const { terms, value, task } = loss;
  const what = task === 'next' ? 'the token that comes next' : 'each hidden token';
  const places = `${terms.length} ${task === 'next' ? 'position' : 'hidden token'}${terms.length === 1 ? '' : 's'}`;
  return [
    first(`loss = average of −log p(${what}), over ${places}`),
    then(
      `(${terms.map((prob, i) => `${i ? '− ' : '−'}log ${num(prob)}`).join(' ')}) / ${terms.length}`,
    ),
    then(`(${terms.map((prob) => num(-Math.log(prob))).join(' + ')}) / ${terms.length}`),
    result(`loss = ${num(value)}`),
  ];
}

// --- Embedding ---------------------------------------------------------------------------

function buildEmbedding(context: BuildContext, detail: EmbeddingDetail): Built {
  const { trace, position } = context;
  const steps: S[] = [];
  const lights: FocusPart[][] = [];
  const token = detail.parts[0]!;
  const width = token.row.length;
  steps.push(
    step(
      'Look up the token’s row',
      [first(`e = E[${token.index}]`), result(`e = ${list(token.row)}`)],
      `The embedding table has a row of ${count(width)} numbers for each of the ${count(context.vocab)} tokens; the ID ${token.index} is the row number.`,
      'e = E[ID]',
    ),
  );
  lights.push([{ kind: 'embedding' }]);
  let current = token.row;
  let name = 'e';
  if (detail.projected) {
    steps.push(
      step(
        'Widen it to the stream',
        [
          first('e′ = Win · e'),
          result(
            'e′ = ',
            ...vector<Z>(detail.projected, (index) => ({
              open: { kind: 'weighted', layer: -1, matrix: 'projectIn', index, token: position },
            })),
          ),
        ],
        `This model keeps its token table ${width} numbers wide and widens each row to the stream’s ${detail.projected.length} with one more matrix.`,
        'e′ᵢ = Σⱼ Win[i, j] · eⱼ',
      ),
    );
    lights.push([{ kind: 'embedding' }]);
    current = detail.projected;
    name = 'e′';
  }
  const added: { name: string; values: Float32Array }[] = [{ name, values: current }];
  for (const part of detail.parts.slice(1)) {
    const label = part.name === 'position' ? 'p' : 's';
    steps.push(
      step(
        part.name === 'position' ? 'Look up the position’s row' : 'Look up the segment’s row',
        [
          first(`${label} = ${part.name === 'position' ? 'P' : 'S'}[${part.index}]`),
          result(`${label} = ${list(part.row)}`),
        ],
        part.name === 'position'
          ? `A second table has a row for each position, so the model knows where the token is. ${tokenName(trace, position)} is token ${position + 1}${part.index !== position ? `; this model counts positions from ${part.index - position}` : ''}.`
          : 'BERT adds a row for the segment the token is in; a single text is segment 0.',
        part.name === 'position' ? 'p = P[position]' : 's = S[segment]',
      ),
    );
    lights.push([{ kind: 'embedding' }]);
    added.push({ name: label, values: part.row });
  }
  if (added.length > 1) {
    const lines: L[] = [first(added.map((entry) => entry.name).join(' + '))];
    if (added.length === 2) lines.push(then(pairs(added[0]!.values, added[1]!.values, '+')));
    else
      lines.push(
        then(
          `[${Array.from(added[0]!.values, (_, i) => added.map((entry) => term(entry.values[i]!)).join(' + ')).join(', ')}]`,
        ),
      );
    lines.push(result(`${detail.norm ? 'sum' : h(0)} = ${list(detail.sum)}`));
    steps.push(
      step(
        'Add them, number by number',
        lines,
        'The rows are added position by position into one vector.',
        `${detail.norm ? 'sum' : 'h₀'}ᵢ = ${added.map((entry) => `${entry.name}ᵢ`).join(' + ')}`,
      ),
    );
    lights.push([{ kind: 'embedding' }]);
  }
  if (detail.norm) {
    steps.push(
      step(
        'Normalize',
        [first(`${h(0)} = Norm(sum)`), result(`${h(0)} = ${list(detail.norm.output)}`)],
        'BERT normalizes the sum before the first layer.',
        'Norm(v) = (v − mean) / √(variance + ε) × w + b',
        { target: { kind: 'embeddingNorm' }, label: 'Norm' },
      ),
    );
    lights.push([{ kind: 'embedding' }]);
  }
  return {
    calc: {
      input: [
        first(`token ${tokenName(trace, position)} at position ${position + 1}, ID ${detail.id}`),
      ],
      steps,
      output: [first(`${h(0)} = ${list(detail.output)}`)],
      warning: mismatch(detail.matches),
    },
    lights,
  };
}

// --- Norms -------------------------------------------------------------------------------

function normSteps(norm: NormDetail, inputName: string, outputName: string): S[] {
  const x = norm.input;
  const n = x.length;
  const squares = Array.from(x, (value) => value * value);
  const steps: S[] = [];
  let scaled: number[];
  if (norm.kind === 'rms') {
    const mean = total(squares) / n;
    const rms = Math.sqrt(mean + norm.eps);
    scaled = Array.from(x, (value) => value / rms);
    steps.push(
      step(
        'Square each number',
        [first(each(x, (value) => `${term(value)}²`)), result(`squares = ${list(squares)}`)],
        'RMS norm scales the vector so that its numbers have a root mean square of 1. The first step squares every number.',
        `${inputName}ᵢ²`,
      ),
      step(
        'Average the squares',
        [
          first(`mean = (${sum(squares)}) / ${n}`),
          then(`${num(total(squares))} / ${n}`),
          result(`mean = ${num(mean)}`),
        ],
        `The mean of the ${count(n)} squares.`,
        `mean = Σ ${inputName}ᵢ² / ${n}`,
      ),
      step(
        'Add ε and take the square root',
        [
          first(`rms = √(${num(mean)} + ${num(norm.eps)})`),
          then(`√${num(mean + norm.eps)}`),
          result(`rms = ${num(rms)}`),
        ],
        'ε is a small constant that keeps the division safe when the vector is close to zero.',
        'rms = √(mean + ε)',
      ),
      step(
        'Divide each number by rms',
        [first(each(x, (value) => `${term(value)} / ${num(rms)}`)), result(list(scaled))],
        'After this the numbers have a root mean square of 1.',
        `${inputName}ᵢ / rms`,
      ),
    );
  } else {
    const mean = total(x) / n;
    const centered = Array.from(x, (value) => value - mean);
    const variance = total(centered.map((value) => value * value)) / n;
    const deviation = Math.sqrt(variance + norm.eps);
    scaled = centered.map((value) => value / deviation);
    steps.push(
      step(
        'Average the numbers',
        [
          first(`mean = (${sum(x)}) / ${n}`),
          then(`${num(total(x))} / ${n}`),
          result(`mean = ${num(mean)}`),
        ],
        `Layer norm moves the vector to a mean of 0 and a variance of 1. First the mean of its ${count(n)} numbers.`,
        `mean = Σ ${inputName}ᵢ / ${n}`,
      ),
      step(
        'Subtract the mean',
        [
          first(each(x, (value) => `${term(value)} − ${term(mean)}`)),
          result(`d = ${list(centered)}`),
        ],
        'Each number minus the mean, so the numbers average to 0.',
        `dᵢ = ${inputName}ᵢ − mean`,
      ),
      step(
        'Average the squared differences',
        [
          first(`variance = (${centered.map((value) => `${term(value)}²`).join(' + ')}) / ${n}`),
          then(`${num(variance * n)} / ${n}`),
          result(`variance = ${num(variance)}`),
        ],
        'The variance: how spread out the numbers are.',
        `variance = Σ dᵢ² / ${n}`,
      ),
      step(
        'Add ε and take the square root',
        [
          first(`sd = √(${num(variance)} + ${num(norm.eps)})`),
          then(`√${num(variance + norm.eps)}`),
          result(`sd = ${num(deviation)}`),
        ],
        'The standard deviation. ε is a small constant that keeps the division safe.',
        'sd = √(variance + ε)',
      ),
      step(
        'Divide each difference by sd',
        [
          first(each(centered, (value) => `${term(value)} / ${num(deviation)}`)),
          result(list(scaled)),
        ],
        'After this the numbers have a mean of 0 and a variance of 1.',
        'dᵢ / sd',
      ),
    );
  }
  const weight = norm.weight;
  const bias = norm.bias;
  if (weight) {
    const out = scaled.map((value, i) => value * weight[i]! + (bias ? bias[i]! : 0));
    steps.push(
      step(
        bias ? 'Scale and shift by the learned weights' : 'Multiply by the learned weights',
        [
          first(
            `[${scaled
              .map(
                (value, i) =>
                  `${term(value)} × ${term(weight[i]!)}${bias ? ` + ${term(bias[i]!)}` : ''}`,
              )
              .join(', ')}]`,
          ),
          result(`${outputName} = ${list(out)}`),
        ],
        bias
          ? 'Each place has a learned weight that scales it and a learned bias that shifts it.'
          : 'Each place has a learned weight that scales it back up or down.',
        bias ? `${outputName}ᵢ = vᵢ × wᵢ + bᵢ` : `${outputName}ᵢ = vᵢ × wᵢ`,
      ),
    );
  }
  return steps;
}

function buildNorm(
  norm: NormDetail,
  inputName: string,
  outputName: string,
  light: FocusPart[],
  dtype?: string,
): Built {
  const steps = normSteps(norm, inputName, outputName);
  return {
    calc: {
      input: [first(`${inputName} = ${list(norm.input)}`)],
      steps,
      output: [first(`${outputName} = ${list(norm.output)}`)],
      warning: mismatch(norm.matches, dtype),
    },
    lights: steps.map(() => light),
  };
}

// --- A layer -----------------------------------------------------------------------------

function buildLayer(context: BuildContext, detail: LayerDetail): Built {
  const { position, trace } = context;
  const layer = detail.layer;
  const into = h(layer);
  const out = h(layer + 1);
  const heads: FocusPart[] = [{ kind: 'heads', layer }];
  const mlp: FocusPart[] = [{ kind: 'mlp', layer }];
  const normLight = (role: NormRole): FocusPart[] => [{ kind: 'norm', layer, role: vizRole(role) }];
  const steps: S[] = [];
  const lights: FocusPart[][] = [];
  const add = (built: S, light: FocusPart[]) => {
    steps.push(built);
    lights.push(light);
  };
  const token = tokenName(trace, position);
  const normStep = (role: NormRole, from: string, to: string, title: string) => {
    const norm = detail.norms[role]!;
    add(
      step(
        title,
        [first(`${to} = Norm(${from})`), result(`${to} = ${list(norm.output)}`)],
        role === 'attention' || role === 'mlp'
          ? `The vector is normalized before the part that reads it, so that part always sees numbers of the same size.`
          : `This model normalizes ${role === 'attentionOut' ? 'after attention' : 'after the MLP'}.`,
        norm.kind === 'rms'
          ? 'Norm(v) = v / √(mean(v²) + ε) × w'
          : 'Norm(v) = (v − mean) / √(variance + ε) × w + b',
        { target: { kind: 'norm', layer, role }, label: 'Norm' },
      ),
      normLight(role),
    );
  };
  const attentionStep = (from: string) =>
    add(
      step(
        'Attention',
        [first(`a = Attention(${from})`), result(`a = ${list(detail.attention!.output)}`)],
        `Attention lets ${token} read the tokens it can see: each head scores them, takes shares of their values and passes the mix on.`,
        'a = Attention(x)',
        { target: { kind: 'attention', layer }, label: 'Attention' },
      ),
      heads,
    );
  const mlpStep = (from: string) =>
    add(
      step(
        'MLP',
        [first(`m = MLP(${from})`), result(`m = ${list(detail.mlp!.output)}`)],
        `The MLP works on ${token}’s vector alone: it widens it to ${count(detail.mlp!.up.length)} hidden units, applies an activation and narrows it back.`,
        'm = MLP(y)',
        { target: { kind: 'mlp', layer }, label: 'MLP' },
      ),
      mlp,
    );
  const addStep = (
    title: string,
    a: [string, Float32Array],
    b: [string, Float32Array],
    to: string,
    values: Float32Array,
    why: string,
  ) =>
    add(
      step(
        title,
        [
          first(`${a[0]} + ${b[0]}`),
          then(pairs(a[1], b[1], '+')),
          result(`${to} = ${list(values)}`),
        ],
        why,
        `${to}ᵢ = ${a[0]}ᵢ + ${b[0]}ᵢ`,
      ),
      [],
    );

  if (detail.skipped) {
    add(
      step(
        'Skipped',
        [first(`${out} = ${into}`), result(`${out} = ${list(detail.output)}`)],
        'This layer is switched off in the Model panel, so it passes the stream on unchanged.',
        `${out} = ${into}`,
      ),
      [],
    );
  } else if (detail.style === 'pre') {
    normStep('attention', into, 'x', 'Normalize before attention');
    attentionStep('x');
    addStep(
      'Add attention’s output to the stream',
      [into, detail.input],
      ['a', detail.attention!.output],
      's',
      detail.mid!,
      'What attention produced is added to the vector, number by number; the vector itself carries on.',
    );
    normStep('mlp', 's', 'y', 'Normalize before the MLP');
    mlpStep('y');
    addStep(
      'Add the MLP’s output to the stream',
      ['s', detail.mid!],
      ['m', detail.mlp!.output],
      out,
      detail.output,
      'What the MLP produced is added the same way. This is the layer’s output.',
    );
  } else if (detail.style === 'parallel') {
    normStep('attention', into, 'x', 'Normalize for attention');
    attentionStep('x');
    normStep('mlp', into, 'y', 'Normalize for the MLP');
    mlpStep('y');
    const a = detail.attention!.output;
    const m = detail.mlp!.output;
    add(
      step(
        'Add both to the stream',
        [
          first(`${into} + a + m`),
          then(
            `[${Array.from(detail.input, (value, i) => `${term(value)} + ${term(a[i]!)} + ${term(m[i]!)}`).join(', ')}]`,
          ),
          result(`${out} = ${list(detail.output)}`),
        ],
        'In this model attention and the MLP read the same vector side by side, and both outputs are added to it.',
        `${out}ᵢ = ${into}ᵢ + aᵢ + mᵢ`,
      ),
      [],
    );
  } else if (detail.style === 'post') {
    attentionStep(into);
    const sum1 = Array.from(detail.input, (value, i) => value + detail.attention!.output[i]!);
    addStep(
      'Add attention’s output',
      [into, detail.input],
      ['a', detail.attention!.output],
      's',
      Float32Array.from(sum1),
      'What attention produced is added to the vector, number by number.',
    );
    normStep('attentionOut', 's', 's′', 'Normalize');
    mlpStep('s′');
    const sum2 = Array.from(detail.mid!, (value, i) => value + detail.mlp!.output[i]!);
    addStep(
      'Add the MLP’s output',
      ['s′', detail.mid!],
      ['m', detail.mlp!.output],
      't',
      Float32Array.from(sum2),
      'What the MLP produced is added the same way.',
    );
    normStep('mlpOut', 't', out, 'Normalize');
  } else {
    attentionStep(into);
    normStep('attentionOut', 'a', 'a′', 'Normalize attention’s output');
    addStep(
      'Add it to the stream',
      [into, detail.input],
      ['a′', detail.norms.attentionOut!.output],
      's',
      detail.mid!,
      'The normalized output of attention is added to the vector.',
    );
    mlpStep('s');
    normStep('mlpOut', 'm', 'm′', 'Normalize the MLP’s output');
    addStep(
      'Add it to the stream',
      ['s', detail.mid!],
      ['m′', detail.norms.mlpOut!.output],
      out,
      detail.output,
      'The normalized output of the MLP is added the same way. This is the layer’s output.',
    );
  }
  return {
    calc: {
      input: [first(`${into} = ${list(detail.input)}`)],
      steps,
      output: [first(`${out} = ${list(detail.output)}`)],
      warning: mismatch(detail.matches, detail.dtype),
    },
    lights,
  };
}

// --- Attention ---------------------------------------------------------------------------

function attentionInput(context: BuildContext, attention: AttentionDetail, name: string): L[] {
  return attention.inputs.map((values, key) =>
    first(`${name}(${tokenName(context.trace, key)}) = ${list(values)}`),
  );
}

function headRange(attention: AttentionDetail, head: number): [number, number] {
  return [head * attention.headDim, (head + 1) * attention.headDim];
}

function groupOf(attention: AttentionDetail, head: number): number {
  return Math.floor(head / Math.max(1, attention.heads / attention.kvHeads));
}

function attentionInputName(detail: LayerDetail): string {
  return detail.style === 'pre' || detail.style === 'parallel' ? 'x' : h(detail.layer);
}

function buildAttention(context: BuildContext, detail: LayerDetail): Built {
  const { trace, position } = context;
  const attention = detail.attention!;
  const layer = detail.layer;
  const x = attentionInputName(detail);
  const token = tokenName(trace, position);
  const lights: FocusPart[][] = [];
  const steps: S[] = [];
  const shared = attention.kvHeads < attention.heads;
  const all: FocusPart[] = [{ kind: 'heads', layer }];
  const add = (built: S, light: FocusPart[] = all) => {
    steps.push(built);
    lights.push(light);
  };
  const bias = (on: boolean, name: string) => (on ? ` + b${name}` : '');
  add(
    step(
      `Query for ${token}`,
      [
        first(`q = ${x}(${token}) · Wq${bias(attention.bias.q, 'q')}`),
        result(
          'q = ',
          ...vector<Z>(attention.q, (index) => ({
            open: { kind: 'weighted', layer, matrix: 'q', index, token: position },
          })),
        ),
      ],
      `Each head compares a query from ${token} with a key from every token it can see. Each number of q is a weighted sum of ${x}: one row of Wq per number. The ${count(attention.q.length)} numbers are ${attention.heads} heads of ${attention.headDim}. Click a number to see its sum.`,
      'qᵢ = Σⱼ xⱼ · Wq[i, j] (+ bq[i])',
    ),
    [{ kind: 'heads', layer, only: 'query' }],
  );
  for (const which of ['k', 'v'] as const) {
    const rowsOf = which === 'k' ? attention.k : attention.v;
    add(
      step(
        which === 'k' ? 'Keys for every token' : 'Values for every token',
        rowsOf.map((values, key) =>
          first(
            `${which}(${tokenName(trace, key)}) = `,
            ...vector<Z>(values, (index) => ({
              open: { kind: 'weighted', layer, matrix: which, index, token: key },
            })),
          ),
        ),
        which === 'k'
          ? `Every token ${token} can see offers a key, made from that token’s ${x} the same way.${shared ? ` There are ${attention.kvHeads} key heads for ${attention.heads} query heads, so each key head serves ${attention.heads / attention.kvHeads} query heads.` : ''}`
          : 'Every token also offers a value: what it passes on to the heads that read it.',
        which === 'k' ? 'kᵢ = Σⱼ xⱼ · Wk[i, j] (+ bk[i])' : 'vᵢ = Σⱼ xⱼ · Wv[i, j] (+ bv[i])',
      ),
      shared ? [{ kind: 'heads', layer, only: 'kv' }] : all,
    );
  }
  const qk = attention.qkNorm;
  const rotary = attention.rotary;
  if (qk) {
    const kRows = qkRows(qk.k, attention.keys);
    add(
      step(
        'Normalize the query and keys',
        [
          first(`q = Norm(q) = ${list(qk.q.output)}`),
          ...kRows.map((values, key) =>
            first(`k(${tokenName(trace, key)}) = Norm(k) = ${list(values)}`),
          ),
        ],
        qk.kind === 'head'
          ? 'This model normalizes each head’s query and keys with an RMS norm before scoring them.'
          : 'This model normalizes the whole query and each whole key with an RMS norm before scoring them.',
        'Norm(v) = v / √(mean(v²) + ε) × w',
      ),
    );
  }
  if (rotary) {
    add(
      step(
        'Turn the query and keys by position',
        [
          first(`q = turn(q, position ${position + 1}) = ${list(attention.qDot)}`),
          ...attention.kDot.map((values, key) =>
            first(`k(${tokenName(trace, key)}) = turn(k, position ${key + 1}) = ${list(values)}`),
          ),
        ],
        `Rotary position embedding turns pairs of numbers in each head by angles that grow with the position, so a score depends on how far apart two tokens are.${rotary.dims < attention.headDim ? ` Here only the first ${rotary.dims} of each head’s ${attention.headDim} numbers turn.` : ''} Open a head to see each turn.`,
        'q′ᵢ = qᵢ · cos θᵢ − qᵢ₊ₕ · sin θᵢ,  θᵢ = position × frequencyᵢ',
      ),
    );
  }
  add(
    step(
      'Scores',
      Array.from({ length: attention.heads }, (_, head) =>
        first(
          {
            text: `head ${head + 1}`,
            open: { kind: 'head', layer, head },
          },
          ': s = ',
          ...vector<Z>(attention.scores[head]!, (key) => ({
            open: { kind: 'score', layer, head, key },
          })),
        ),
      ),
      `Each head scores every token by the dot product of its query with that token’s key, times ${num(attention.scale)}${Math.abs(attention.scale * Math.sqrt(attention.headDim) - 1) < 1e-3 ? ` (1/√${attention.headDim})` : ''}. One score per token: ${attention.keys} for each head.`,
      's(j) = q · k(j) × scale',
    ),
  );
  add(
    step(
      'Shares',
      Array.from({ length: attention.heads }, (_, head) =>
        first(
          {
            text: `head ${head + 1}`,
            open: { kind: 'head', layer, head },
          },
          `: p = softmax(s) = ${list(attention.probs[head]!)}`,
        ),
      ),
      'A softmax turns each head’s scores into shares that are positive and add up to 1.',
      'p(j) = e^s(j) / Σₖ e^s(k)',
    ),
  );
  add(
    step(
      'Mix the values',
      Array.from({ length: attention.heads }, (_, head) => {
        const [start, end] = headRange(attention, head);
        const label = {
          text: `head ${head + 1}`,
          open: { kind: 'head', layer, head } as Z,
        };
        if (attention.silenced.includes(head))
          return first(label, ': o = 0, switched off in the Model panel');
        return first(
          label,
          ': o = ',
          ...vector<Z>(attention.mixed.subarray(start, end), (dim) => ({
            open: { kind: 'mix', layer, head, dim },
          })),
        );
      }),
      `Each head adds up the value vectors, each times its share. The heads’ results sit side by side: ${attention.heads} × ${attention.headDim} = ${count(attention.mixed.length)} numbers.`,
      'o = Σⱼ p(j) · v(j)',
    ),
  );
  add(
    step(
      'Output projection',
      [
        first(`a = o · Wo${bias(attention.bias.o, 'o')}`),
        result(
          'a = ',
          ...vector<Z>(attention.output, (index) => ({
            open: { kind: 'weighted', layer, matrix: 'o', index, token: position },
          })),
        ),
      ],
      `A last matrix mixes the heads’ results into ${count(attention.output.length)} numbers, the size of the stream.`,
      'aᵢ = Σⱼ oⱼ · Wo[i, j] (+ bo[i])',
    ),
  );
  return {
    calc: {
      input: attentionInput(context, attention, x),
      steps,
      output: [first(`a = ${list(attention.output)}`)],
      warning: mismatch(attention.matches, detail.dtype),
    },
    lights,
  };
}

/** A q/k norm's rows as vectors per key position. */
function qkRows(norm: NormDetail, keys: number): Float32Array[] {
  const values = norm.output;
  const width = values.length / keys;
  return Array.from({ length: keys }, (_, key) => values.subarray(key * width, (key + 1) * width));
}

// --- One head ----------------------------------------------------------------------------

function turnLines(
  name: string,
  before: ArrayLike<number>,
  after: ArrayLike<number>,
  cos: ArrayLike<number>,
  sin: ArrayLike<number>,
): L[] {
  const size = cos.length;
  const half = size / 2;
  const written = Array.from(before, (value, i) => {
    if (i >= size) return term(value);
    const partner = i < half ? before[i + half]! : before[i - half]!;
    const sign = i < half ? '−' : '+';
    return `${term(value)} × ${term(cos[i]!)} ${sign} ${term(partner)} × ${term(sin[i]!)}`;
  });
  return [
    first(`${name}: cos = ${list(cos)}`),
    first(`${name}: sin = ${list(sin)}`),
    first(`${name} = [${written.join(', ')}]`),
    result(`${name} = ${list(after)}`),
  ];
}

function rmsLines(
  name: string,
  values: ArrayLike<number>,
  weight: ArrayLike<number>,
  eps: number,
  out: ArrayLike<number>,
): L[] {
  const n = values.length;
  const squares = Array.from(values, (value) => value * value);
  const rms = Math.sqrt(total(squares) / n + eps);
  return [
    first(
      `${name}: rms = √((${squares.map((_, i) => `${term(values[i]!)}²`).join(' + ')}) / ${n} + ${num(eps)})`,
    ),
    then(`√(${num(total(squares))} / ${n} + ${num(eps)}) = ${num(rms)}`),
    first(
      `${name} = [${Array.from(values, (value, i) => `${term(value)} / ${num(rms)} × ${term(weight[i]!)}`).join(', ')}]`,
    ),
    result(`${name} = ${list(out)}`),
  ];
}

function buildHead(context: BuildContext, detail: LayerDetail, head: number): Built {
  const { trace, position } = context;
  const attention = detail.attention!;
  const layer = detail.layer;
  const x = attentionInputName(detail);
  const token = tokenName(trace, position);
  const group = groupOf(attention, head);
  const [qs, qe] = headRange(attention, head);
  const [ks, ke] = headRange(attention, group);
  const light: FocusPart[] = [{ kind: 'heads', layer, head }];
  const steps: S[] = [];
  const keyName = (key: number) => tokenName(trace, key);
  const off = attention.silenced.includes(head);
  steps.push(
    step(
      `Query for ${token}`,
      [
        first(`q = ${x}(${token}) · Wq, rows ${qs + 1} to ${qe}${attention.bias.q ? ' + bq' : ''}`),
        result(
          'q = ',
          ...vector<Z>(attention.q.subarray(qs, qe), (index) => ({
            open: { kind: 'weighted', layer, matrix: 'q', index: qs + index, token: position },
          })),
        ),
      ],
      `Head ${head + 1} uses ${attention.headDim} of the query’s numbers. Each is a weighted sum of ${x}; click one to see its sum.`,
      'qᵢ = Σⱼ xⱼ · Wq[i, j] (+ bq[i])',
    ),
  );
  for (const which of ['k', 'v'] as const) {
    const rowsOf = which === 'k' ? attention.k : attention.v;
    steps.push(
      step(
        which === 'k' ? 'Keys' : 'Values',
        rowsOf.map((values, key) =>
          first(
            `${which}(${keyName(key)}) = `,
            ...vector<Z>(values.subarray(ks, ke), (index) => ({
              open: { kind: 'weighted', layer, matrix: which, index: ks + index, token: key },
            })),
          ),
        ),
        which === 'k'
          ? `The key of every token this head can see${attention.kvHeads < attention.heads ? `, from key head ${group + 1}, which this head shares` : ''}.`
          : 'The value of every token: what the head passes on in proportion to its share.',
        which === 'k' ? 'kᵢ = Σⱼ xⱼ · Wk[i, j] (+ bk[i])' : 'vᵢ = Σⱼ xⱼ · Wv[i, j] (+ bv[i])',
      ),
    );
  }
  let qBefore: ArrayLike<number> = attention.q.subarray(qs, qe);
  let kBefore = attention.k.map((values) => values.subarray(ks, ke));
  const qk = attention.qkNorm;
  if (qk && qk.kind === 'head' && qk.q.weight && qk.k.weight) {
    const qOut = qk.q.output.subarray(qs, qe);
    const kRows = qkRows(qk.k, attention.keys).map((values) => values.subarray(ks, ke));
    steps.push(
      step(
        'Normalize the query and keys',
        [
          ...rmsLines('q', qBefore, qk.q.weight, qk.q.eps, qOut),
          ...kBefore.flatMap((values, key) =>
            rmsLines(`k(${keyName(key)})`, values, qk.k.weight!, qk.k.eps, kRows[key]!),
          ),
        ],
        'This model scales each head’s query and keys to a root mean square of 1, then by learned weights, before scoring.',
        'Norm(v) = v / √(mean(v²) + ε) × w',
      ),
    );
    qBefore = qOut;
    kBefore = kRows;
  } else if (qk) {
    const qOut = qk.q.output.subarray(qs, qe);
    const kRows = qkRows(qk.k, attention.keys).map((values) => values.subarray(ks, ke));
    steps.push(
      step(
        'Normalize the query and keys',
        [
          first(`q = ${list(qOut)}`),
          ...kRows.map((values, key) => first(`k(${keyName(key)}) = ${list(values)}`)),
        ],
        'This model normalizes the whole query and each whole key over all heads together; these are this head’s numbers of the results. Zoom out to Attention for the full vectors.',
        'Norm(v) = v / √(mean(v²) + ε) × w',
      ),
    );
    qBefore = qOut;
    kBefore = kRows;
  }
  const qDot = attention.qDot.subarray(qs, qe);
  const kDot = attention.kDot.map((values) => values.subarray(ks, ke));
  const rotary = attention.rotary;
  if (rotary) {
    steps.push(
      step(
        'Turn the query and keys by position',
        [
          ...turnLines('q', qBefore, qDot, rotary.cos[position]!, rotary.sin[position]!),
          ...kBefore.flatMap((values, key) =>
            turnLines(`k(${keyName(key)})`, values, kDot[key]!, rotary.cos[key]!, rotary.sin[key]!),
          ),
        ],
        `Each number is paired with the one ${rotary.dims / 2} places away, and the pair is turned by an angle θ that depends on the position: cos and sin of those angles are listed first.${rotary.dims < attention.headDim ? ` Numbers past the first ${rotary.dims} are not turned.` : ''}`,
        `q′ᵢ = qᵢ · cos θᵢ − qᵢ₊${rotary.dims / 2} · sin θᵢ for the first half; q′ᵢ = qᵢ · cos θᵢ + qᵢ₋${rotary.dims / 2} · sin θᵢ for the second`,
      ),
    );
  }
  const scale = attention.scale;
  const scores = attention.scores[head]!;
  const raws = kDot.map((values) => dot(qDot, values));
  steps.push(
    step(
      'Scores',
      kDot.map((_, key) =>
        first(
          `s(${keyName(key)}) = q · k(${keyName(key)}) × ${num(scale)} = `,
          {
            text: num(raws[key]!),
            open: { kind: 'score', layer, head, key },
          },
          ` × ${num(scale)} = ${num(scores[key]!)}`,
        ),
      ),
      `The head scores each token by the dot product of its query with that token’s key, times ${num(scale)}. Click a dot product to see all ${attention.headDim} of its products.`,
      's(j) = q · k(j) × scale',
    ),
  );
  const top = Math.max(...Array.from(scores));
  const powers = Array.from(scores, (value) => Math.exp(value - top));
  const sumPowers = total(powers);
  steps.push(
    step(
      'Shares',
      [
        first(`largest score = ${num(top)}`),
        first(each(scores, (value) => `e^(${num(value)} − ${num(top)})`)),
        result(`e = ${list(powers)}`),
        first(`total = ${sum(powers)}`),
        result(`total = ${num(sumPowers)}`),
        first(each(powers, (value) => `${num(value)} / ${num(sumPowers)}`)),
        result(`p = ${list(attention.probs[head]!)}`),
      ],
      'The softmax raises e to each score and divides by the total, so the shares are positive and add up to 1. Subtracting the largest score first keeps the powers small and does not change the shares.',
      'p(j) = e^(s(j) − max s) / Σₖ e^(s(k) − max s)',
    ),
  );
  const probs = attention.probs[head]!;
  const mixed = attention.mixed.subarray(qs, qe);
  steps.push(
    step(
      off ? 'Switched off' : 'Mix the values',
      off
        ? [first('o = 0'), result(`o = ${list(mixed)}`)]
        : [
            first(
              `o = ${Array.from(probs, (share, key) => `${num(share)} × v(${keyName(key)})`).join(' + ')}`,
            ),
            result(
              'o = ',
              ...vector<Z>(mixed, (dim) => ({ open: { kind: 'mix', layer, head, dim } })),
            ),
          ],
      off
        ? `Head ${head + 1} is switched off in the Model panel, so its output is set to zero.`
        : 'The head adds up every token’s value vector times its share. Click a number to see its sum.',
      'o = Σⱼ p(j) · v(j)',
    ),
  );
  return {
    calc: {
      input: attentionInput(context, attention, x),
      steps,
      output: [
        first(`o = ${list(mixed)}`),
        first(
          `numbers ${qs + 1} to ${qe} of the ${count(attention.mixed.length)} the output projection reads`,
        ),
      ],
      warning: mismatch(attention.matches, detail.dtype),
    },
    lights: steps.map(() => light),
  };
}

// --- The MLP -----------------------------------------------------------------------------

const ACTIVATIONS: Record<
  MlpDetail['activation'],
  { name: string; formula: string; write(z: number): string; why: string }
> = {
  silu: {
    name: 'silu',
    formula: 'silu(z) = z / (1 + e^(−z))',
    write: (z) => `${term(z)} / (1 + e^(${num(-z)}))`,
    why: 'SiLU lets positive values through almost unchanged and pulls negative ones toward zero.',
  },
  gelu: {
    name: 'gelu',
    formula: 'gelu(z) = 0.5 × z × (1 + erf(z / √2))',
    write: (z) => `0.5 × ${term(z)} × (1 + erf(${num(z / Math.SQRT2)}))`,
    why: 'GELU scales each value by the chance that a standard normal value is below it: positive values pass, negative ones fade.',
  },
  gelu_tanh: {
    name: 'gelu',
    formula: 'gelu(z) = 0.5 × z × (1 + tanh(0.7979 × (z + 0.04472 × z³)))',
    write: (z) =>
      `0.5 × ${term(z)} × (1 + tanh(${num(Math.sqrt(2 / Math.PI) * (z + 0.044715 * z ** 3))}))`,
    why: 'This GELU uses a tanh curve that closely follows the exact one.',
  },
  relu: {
    name: 'relu',
    formula: 'relu(z) = max(0, z)',
    write: (z) => `max(0, ${num(z)})`,
    why: 'ReLU keeps positive values and turns negative ones into zero.',
  },
  quick_gelu: {
    name: 'gelu',
    formula: 'gelu(z) = z / (1 + e^(−1.702 × z))',
    write: (z) => `${term(z)} / (1 + e^(${num(-1.702 * z)}))`,
    why: 'This GELU uses a sigmoid that closely follows the exact curve.',
  },
  other: {
    name: 'act',
    formula: 'act(z)',
    write: (z) => `act(${num(z)})`,
    why: 'The activation this model uses is not one the app can write out.',
  },
};

function buildMlp(context: BuildContext, detail: LayerDetail): Built {
  const mlp = detail.mlp!;
  const layer = detail.layer;
  const name = mlpInputName(detail);
  const activation = ACTIVATIONS[mlp.activation];
  const steps: S[] = [];
  const lights: FocusPart[][] = [];
  const unitOpener = (index: number) => ({
    open: { kind: 'neuron', layer, unit: index } as Z,
  });
  const matrixStep = (
    matrix: Matrix,
    title: string,
    symbol: string,
    weights: string,
    values: Float32Array,
    hasBias: boolean,
    why: string,
    formula: string,
    light: FocusPart[],
  ) => {
    steps.push(
      step(
        title,
        [
          first(`${symbol} = ${name} · ${weights}${hasBias ? ` + b` : ''}`),
          result(
            `${symbol} = `,
            ...vector<Z>(values, (index) => ({
              open: { kind: 'weighted', layer, matrix, index, token: context.position },
            })),
          ),
        ],
        why,
        formula,
      ),
    );
    lights.push(light);
  };
  const hidden = count(mlp.up.length);
  if (mlp.gated) {
    matrixStep(
      'gate',
      'Gate',
      'g',
      'Wg',
      mlp.gate!,
      mlp.bias.gate,
      `${hidden} hidden units each take a weighted sum of ${name}: the gate decides how much of each unit gets through. Click a number to see its sum.`,
      'gᵢ = Σⱼ yⱼ · Wg[i, j]',
      [{ kind: 'mlp', layer, matrix: 'gate' }],
    );
    matrixStep(
      'up',
      'Up',
      'u',
      'Wu',
      mlp.up,
      mlp.bias.up,
      'A second weighted sum per unit: the value the gate lets through.',
      'uᵢ = Σⱼ yⱼ · Wu[i, j]',
      [{ kind: 'mlp', layer, matrix: 'up' }],
    );
    steps.push(
      step(
        'Activation',
        [
          first(`${activation.name}(g) = ${each(mlp.gate!, (value) => activation.write(value))}`),
          result(`${activation.name}(g) = `, ...vector<Z>(mlp.act, unitOpener)),
        ],
        activation.why,
        activation.formula,
      ),
    );
    lights.push([{ kind: 'mlp', layer }]);
    steps.push(
      step(
        'Multiply by the up values',
        [
          first(pairs(mlp.act, mlp.up, '×', num)),
          result('r = ', ...vector<Z>(mlp.product!, unitOpener)),
        ],
        'Each unit’s activated gate times its up value. Click a number to follow one unit through.',
        `rᵢ = ${activation.name}(gᵢ) × uᵢ`,
      ),
    );
    lights.push([{ kind: 'mlp', layer }]);
    matrixStep(
      'down',
      'Down',
      'm',
      'Wd',
      mlp.output,
      mlp.bias.down,
      `The ${hidden} units are summed back into ${count(mlp.output.length)} numbers, the size of the stream.`,
      'mᵢ = Σⱼ rⱼ · Wd[i, j]',
      [{ kind: 'mlp', layer, matrix: 'down' }],
    );
  } else {
    matrixStep(
      'up',
      'Hidden units',
      'z',
      'W1',
      mlp.up,
      mlp.bias.up,
      `${hidden} hidden units each take a weighted sum of ${name}. Click a number to see its sum.`,
      'zᵢ = Σⱼ yⱼ · W1[i, j] + b1[i]',
      [{ kind: 'mlp', layer, matrix: 'up' }],
    );
    steps.push(
      step(
        'Activation',
        [
          first(`${activation.name}(z) = ${each(mlp.up, (value) => activation.write(value))}`),
          result(`${activation.name}(z) = `, ...vector<Z>(mlp.act, unitOpener)),
        ],
        activation.why,
        activation.formula,
      ),
    );
    lights.push([{ kind: 'mlp', layer }]);
    matrixStep(
      'down',
      'Output',
      'm',
      'W2',
      mlp.output,
      mlp.bias.down,
      `The ${hidden} activated units are summed back into ${count(mlp.output.length)} numbers, the size of the stream.`,
      'mᵢ = Σⱼ aⱼ · W2[i, j] + b2[i]',
      [{ kind: 'mlp', layer, matrix: 'down' }],
    );
  }
  return {
    calc: {
      input: [first(`${name} = ${list(mlp.input)}`)],
      steps,
      output: [first(`m = ${list(mlp.output)}`)],
      warning: mismatch(mlp.matches, detail.dtype),
    },
    lights,
  };
}

function mlpInputName(detail: LayerDetail): string {
  if (detail.style === 'pre' || detail.style === 'parallel') return 'y';
  return detail.style === 'post' ? 's′' : 's';
}

function sumLines(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  bias: number | null,
  name: string,
): { lines: L[]; value: number } {
  const productsOf = Array.from(a, (value, i) => value * b[i]!);
  const summed = total(productsOf);
  const lines: L[] = [
    first(products(a, b)),
    then(sum(productsOf)),
    result(`${name} = ${num(summed)}`),
  ];
  if (bias !== null) {
    lines.push(first(`${num(summed)} + ${term(bias)}`), result(`${name} = ${num(summed + bias)}`));
    return { lines, value: summed + bias };
  }
  return { lines, value: summed };
}

function buildNeuron(
  context: BuildContext,
  detail: LayerDetail,
  unit: number,
  gate: WeightSlice | undefined,
  up: WeightSlice,
  down: WeightSlice,
): Built {
  const mlp = detail.mlp!;
  const name = mlpInputName(detail);
  const activation = ACTIVATIONS[mlp.activation];
  const light: FocusPart[][] = [];
  const steps: S[] = [];
  const input = mlp.input;
  const point: FocusPart[] = [{ kind: 'mlp', layer: detail.layer }];
  let hiddenValue: number;
  let actValue: number;
  if (mlp.gated && gate) {
    const g = sumLines(input, gate.values, gate.bias, 'g');
    const u = sumLines(input, up.values, up.bias, 'u');
    steps.push(
      step(
        `Gate`,
        g.lines,
        `Unit ${unit + 1}’s gate: every number of ${name} times its weight in row ${unit + 1} of Wg, added up.`,
        `g = Σⱼ ${name}ⱼ · Wg[${unit + 1}, j]`,
      ),
      step(
        `Up`,
        u.lines,
        `The unit’s up value, the same way with row ${unit + 1} of Wu.`,
        `u = Σⱼ ${name}ⱼ · Wu[${unit + 1}, j]`,
      ),
    );
    light.push(
      [{ kind: 'mlp', layer: detail.layer, matrix: 'gate' }],
      [{ kind: 'mlp', layer: detail.layer, matrix: 'up' }],
    );
    actValue = mlp.act[unit]!;
    steps.push(
      step(
        'Activation',
        [
          first(`${activation.name}(g) = ${activation.write(g.value)}`),
          result(`${activation.name}(g) = ${num(actValue)}`),
        ],
        activation.why,
        activation.formula,
      ),
    );
    light.push(point);
    hiddenValue = mlp.product![unit]!;
    steps.push(
      step(
        'Multiply by the up value',
        [first(`${num(actValue)} × ${term(u.value)}`), result(`r = ${num(hiddenValue)}`)],
        'The activated gate times the up value: what this unit passes on.',
        `r = ${activation.name}(g) × u`,
      ),
    );
    light.push(point);
  } else {
    const z = sumLines(input, up.values, up.bias, 'z');
    steps.push(
      step(
        'Hidden unit',
        z.lines,
        `Unit ${unit + 1}: every number of ${name} times its weight in row ${unit + 1} of W1, added up.`,
        `z = Σⱼ ${name}ⱼ · W1[${unit + 1}, j] + b1`,
      ),
    );
    light.push([{ kind: 'mlp', layer: detail.layer, matrix: 'up' }]);
    hiddenValue = mlp.act[unit]!;
    steps.push(
      step(
        'Activation',
        [
          first(`${activation.name}(z) = ${activation.write(z.value)}`),
          result(`a = ${num(hiddenValue)}`),
        ],
        activation.why,
        activation.formula,
      ),
    );
    light.push(point);
  }
  const contribution = Array.from(down.values, (weight) => hiddenValue * weight);
  steps.push(
    step(
      'What it adds to the output',
      [
        first(`${num(hiddenValue)} × Wd[:, ${unit + 1}]`),
        then(each(down.values, (weight) => `${term(hiddenValue)} × ${term(weight)}`)),
        result(list(contribution)),
      ],
      `The unit’s value times its column of the down matrix: its share of m. The MLP’s output m is the sum of these vectors over all ${count(mlp.up.length)} units${mlp.bias.down ? ', plus the bias' : ''}.`,
      `m = Σᵤ rᵤ · Wd[:, u]${mlp.bias.down ? ' + b' : ''}`,
    ),
  );
  light.push([{ kind: 'mlp', layer: detail.layer, matrix: 'down' }]);
  return {
    calc: {
      input: [first(`${name} = ${list(input)}`)],
      steps,
      output: [first(list(contribution))],
      warning: mismatch(mlp.matches, detail.dtype),
    },
    lights: light,
  };
}

// --- The output end ----------------------------------------------------------------------

function buildOutput(context: BuildContext, detail: OutputDetail): Built {
  const { trace } = context;
  const last = h(trace.layerCount);
  const steps: S[] = [];
  const lights: FocusPart[][] = [];
  let name = last;
  if (detail.norm) {
    steps.push(
      step(
        'Final norm',
        [first(`n = Norm(${last})`), result(`n = ${list(detail.norm.output)}`)],
        'The stream is normalized once more before the output layer reads it.',
        detail.norm.kind === 'rms'
          ? 'Norm(v) = v / √(mean(v²) + ε) × w'
          : 'Norm(v) = (v − mean) / √(variance + ε) × w + b',
        { target: { kind: 'finalNorm' }, label: 'Norm' },
      ),
    );
    lights.push([{ kind: 'norm', layer: null }]);
    name = 'n';
  }
  if (detail.projected) {
    steps.push(
      step(
        'Narrow it to the output layer',
        [
          first(`n′ = ${name} · Wout`),
          result(
            'n′ = ',
            ...vector<Z>(detail.projected, (index) => ({
              open: {
                kind: 'weighted',
                layer: -1,
                matrix: 'projectOut',
                index,
                token: trace.tokens.length - 1,
              },
            })),
          ),
        ],
        `This model narrows the stream to ${detail.projected.length} numbers before scoring tokens.`,
        'n′ᵢ = Σⱼ nⱼ · Wout[i, j]',
      ),
    );
    lights.push([{ kind: 'output' }]);
    name = 'n′';
  }
  steps.push(
    step(
      'Score every token',
      [
        first(
          `z(token) = ${name} · W_U[token]${detail.bias ? ' + b' : ''}, for each of the ${count(detail.vocab)} tokens`,
        ),
        ...detail.ids.map((id, rank) =>
          first(`z(${quote(trace.texts.get(id) ?? '')}) = `, {
            text: num(detail.logits[rank]!),
            open: { kind: 'logit', rank },
          }),
        ),
        ...(detail.ids.length < detail.vocab
          ? [first(`the other ${count(detail.vocab - detail.ids.length)} tokens score lower`)]
          : []),
      ],
      `The output layer has a row of weights for each of the ${count(detail.vocab)} tokens. A token’s score is the dot product of its row with ${name}.${detail.ids.length < detail.vocab ? ` These are the ${detail.ids.length} highest;` : ''} Click a score to see all its products.`,
      `z(t) = Σᵢ ${name}ᵢ · W_U[t, i]`,
    ),
  );
  lights.push([{ kind: 'output' }]);
  steps.push(
    step(
      'Add up e to every score',
      [
        first(`total = sum of e^z(t) over all ${count(detail.vocab)} tokens`),
        then(`e^${num(detail.logTotal)}`),
        result(`total = ${num(Math.exp(detail.logTotal))}`),
      ],
      'The softmax divides each e^z by this total, so the probabilities add up to 1. It is written as a power of e because the powers get very large.',
      'total = Σₜ e^z(t)',
    ),
  );
  lights.push([{ kind: 'output' }]);
  steps.push(
    step(
      'Probabilities',
      detail.ids.map((id, rank) => {
        const z = detail.logits[rank]!;
        return first(
          `p(${quote(trace.texts.get(id) ?? '')}) = e^${num(z)} / e^${num(detail.logTotal)} = e^(${num(z - detail.logTotal)}) = ${percent(Math.exp(z - detail.logTotal))}`,
        );
      }),
      'Each probability is e to the score over the total.',
      'p(t) = e^z(t) / total = e^(z(t) − log total)',
    ),
  );
  lights.push([{ kind: 'output' }]);
  const top = detail.ids[0];
  return {
    calc: {
      input: [first(`${last} = ${list(detail.input)}`)],
      steps,
      output:
        top !== undefined
          ? [
              first(
                `next token = ${quote(trace.texts.get(top) ?? '')} (${percent(Math.exp(detail.logits[0]! - detail.logTotal))})`,
              ),
            ]
          : [],
      warning: mismatch(detail.matches),
    },
    lights,
  };
}

// --- Single numbers ----------------------------------------------------------------------

function dotSteps(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  aName: string,
  bName: string,
  bias: number | null,
): { steps: S[]; value: number } {
  const productsOf = Array.from(a, (value, i) => value * b[i]!);
  const summed = total(productsOf);
  const steps: S[] = [
    step(
      'Multiply each pair',
      [first(pairs(a, b, '×')), result(list(productsOf))],
      `Each number of ${aName} times the number in the same place of ${bName}.`,
      `${aName}ᵢ × ${bName}ᵢ`,
    ),
    step(
      'Add them up',
      [first(sum(productsOf)), result(num(summed))],
      `The ${count(productsOf.length)} products added together: the dot product.`,
      `Σᵢ ${aName}ᵢ × ${bName}ᵢ`,
    ),
  ];
  if (bias !== null)
    steps.push(
      step(
        'Add the bias',
        [first(`${num(summed)} + ${term(bias)}`), result(num(summed + bias))],
        'Each output number has a learned bias that is added to its sum.',
        'Σᵢ aᵢ × bᵢ + bias',
      ),
    );
  return { steps, value: summed + (bias ?? 0) };
}

function recordedNote(value: number, recorded: number, dtype: string | undefined): L[] {
  if (agrees(value, recorded, dtype === 'float32' || !dtype ? 2e-3 : 1.5e-2)) return [];
  return [
    first(
      `the model computed ${num(recorded)}${dtype && dtype !== 'float32' ? `, rounding in ${dtype}` : ''}`,
    ),
  ];
}

function buildWeighted(
  context: BuildContext,
  scope: Extract<Scope, { kind: 'weighted' }>,
  row: WeightSlice,
): Built | null {
  const { trace } = context;
  let input: ArrayLike<number>;
  let inputName: string;
  let recorded: number;
  let light: FocusPart[];
  let dtype: string | undefined;
  const label = `${({ q: 'q', k: 'k', v: 'v', o: 'a', gate: 'g', up: 'u', down: 'm', embed: 'e', position: 'p', unembed: 'z', projectIn: 'e′', projectOut: 'n′' } as const)[scope.matrix]}`;
  const matrixName = (
    {
      q: 'Wq',
      k: 'Wk',
      v: 'Wv',
      o: 'Wo',
      gate: 'Wg',
      up: 'Wu',
      down: 'Wd',
      embed: 'E',
      position: 'P',
      unembed: 'W_U',
      projectIn: 'Win',
      projectOut: 'Wout',
    } as const
  )[scope.matrix];
  if (scope.layer >= 0) {
    const detail = get<LayerDetail>(context, {
      kind: 'layer',
      layer: scope.layer,
      position: context.position,
    });
    if (!detail?.attention || !detail.mlp) return null;
    const attention = detail.attention;
    const mlp = detail.mlp;
    dtype = detail.dtype;
    const x = attentionInputName(detail);
    switch (scope.matrix) {
      case 'q':
      case 'k':
      case 'v':
        input = attention.inputs[scope.token] ?? attention.inputs[0]!;
        inputName = `${x}(${tokenName(trace, scope.token)})`;
        recorded =
          scope.matrix === 'q'
            ? attention.q[scope.index]!
            : (scope.matrix === 'k' ? attention.k : attention.v)[scope.token]![scope.index]!;
        light = [
          {
            kind: 'heads',
            layer: scope.layer,
            only: scope.matrix === 'q' || attention.kvHeads === attention.heads ? undefined : 'kv',
          },
        ];
        break;
      case 'o':
        input = attention.mixed;
        inputName = 'o';
        recorded = attention.output[scope.index]!;
        light = [{ kind: 'heads', layer: scope.layer }];
        break;
      case 'gate':
      case 'up':
        input = mlp.input;
        inputName = mlpInputName(detail);
        recorded = (scope.matrix === 'gate' ? mlp.gate! : mlp.up)[scope.index]!;
        light = [{ kind: 'mlp', layer: scope.layer, matrix: scope.matrix }];
        break;
      case 'down':
        input = mlp.gated ? mlp.product! : mlp.act;
        inputName = mlp.gated ? 'r' : 'a';
        recorded = mlp.output[scope.index]!;
        light = [{ kind: 'mlp', layer: scope.layer, matrix: 'down' }];
        break;
      default:
        return null;
    }
  } else if (scope.matrix === 'projectIn') {
    const detail = get<EmbeddingDetail>(context, { kind: 'embedding', position: context.position });
    if (!detail?.projected) return null;
    input = detail.parts[0]!.row;
    inputName = 'e';
    recorded = detail.projected[scope.index]!;
    light = [{ kind: 'embedding' }];
  } else {
    const detail = get<OutputDetail>(context, { kind: 'output' });
    if (!detail) return null;
    input = scope.matrix === 'projectOut' ? (detail.norm?.output ?? detail.input) : detail.vector;
    inputName = 'n';
    recorded = scope.matrix === 'projectOut' ? detail.projected![scope.index]! : detail.logits[0]!;
    light = [{ kind: 'output' }];
  }
  const weightName = `${matrixName}[${scope.index + 1}]`;
  const { steps, value } = dotSteps(input, row.values, inputName, weightName, row.bias);
  return {
    calc: {
      input: [
        first(`${inputName} = ${list(input)}`),
        first(`${weightName} = row ${scope.index + 1} of ${matrixName} = ${list(row.values)}`),
        ...(row.bias !== null ? [first(`bias = ${num(row.bias)}`)] : []),
      ],
      steps,
      output: [
        first(`${label}[${scope.index + 1}] = ${num(value)}`),
        ...recordedNote(value, recorded, dtype),
      ],
    },
    lights: steps.map(() => light),
  };
}

function buildScore(context: BuildContext, detail: LayerDetail, head: number, key: number): Built {
  const attention = detail.attention!;
  const group = groupOf(attention, head);
  const [qs, qe] = headRange(attention, head);
  const [ks, ke] = headRange(attention, group);
  const q = attention.qDot.subarray(qs, qe);
  const k = attention.kDot[key]!.subarray(ks, ke);
  const name = `k(${tokenName(context.trace, key)})`;
  const { steps, value } = dotSteps(q, k, 'q', name, null);
  const score = value * attention.scale;
  steps.push(
    step(
      'Scale',
      [first(`${num(value)} × ${num(attention.scale)}`), result(`s = ${num(score)}`)],
      'Scaling the dot product keeps scores in a range where the softmax still spreads its shares.',
      's = q · k × scale',
    ),
  );
  return {
    calc: {
      input: [first(`q = ${list(q)}`), first(`${name} = ${list(k)}`)],
      steps,
      output: [
        first(`s(${tokenName(context.trace, key)}) = ${num(score)}`),
        ...recordedNote(score, attention.scores[head]![key]!, detail.dtype),
      ],
    },
    lights: steps.map(() => [{ kind: 'heads', layer: detail.layer, head }]),
  };
}

function buildMix(context: BuildContext, detail: LayerDetail, head: number, dim: number): Built {
  const attention = detail.attention!;
  const group = groupOf(attention, head);
  const probs = attention.probs[head]!;
  const values = attention.v.map((row) => row[group * attention.headDim + dim]!);
  const { steps, value } = dotSteps(probs, values, 'p', `v[${dim + 1}]`, null);
  const recorded = attention.mixed[head * attention.headDim + dim]!;
  return {
    calc: {
      input: [
        first(`p = ${list(probs)}`),
        first(
          `v[${dim + 1}] = number ${dim + 1} of each value = [${attention.v
            .map((_, key) => `${tokenName(context.trace, key)}: ${num(values[key]!)}`)
            .join(', ')}]`,
        ),
      ],
      steps,
      output: [
        first(`o[${dim + 1}] = ${num(value)}`),
        ...(attention.silenced.includes(head)
          ? [first('the head is switched off, so the model uses 0')]
          : recordedNote(value, recorded, detail.dtype)),
      ],
    },
    lights: steps.map(() => [{ kind: 'heads', layer: detail.layer, head }]),
  };
}

function buildLogit(
  context: BuildContext,
  detail: OutputDetail,
  rank: number,
  row: WeightSlice,
): Built {
  const id = detail.ids[rank]!;
  const name = `W_U[${quote(context.trace.texts.get(id) ?? '')}]`;
  const { steps, value } = dotSteps(
    detail.vector,
    row.values,
    detail.projected ? 'n′' : 'n',
    name,
    row.bias,
  );
  return {
    calc: {
      input: [
        first(`${detail.projected ? 'n′' : 'n'} = ${list(detail.vector)}`),
        first(`${name} = ${list(row.values)}`),
      ],
      steps,
      output: [first(`z = ${num(value)}`), ...recordedNote(value, detail.logits[rank]!, undefined)],
    },
    lights: steps.map(() => [{ kind: 'output' }]),
  };
}

// --- Dispatch ----------------------------------------------------------------------------

/** The calculation of a part, or null while its numbers are still being read. */
export function buildScope(scope: Scope, context: BuildContext, text: string): Built | null {
  const { position } = context;
  const layerOf = (layer: number) => get<LayerDetail>(context, { kind: 'layer', layer, position });
  switch (scope.kind) {
    case 'model':
      return buildModel(context, text);
    case 'embedding': {
      const detail = get<EmbeddingDetail>(context, { kind: 'embedding', position });
      return detail ? buildEmbedding(context, detail) : null;
    }
    case 'embeddingNorm': {
      const detail = get<EmbeddingDetail>(context, { kind: 'embedding', position });
      return detail?.norm ? buildNorm(detail.norm, 'sum', h(0), [{ kind: 'embedding' }]) : null;
    }
    case 'finalNorm': {
      const detail = get<OutputDetail>(context, { kind: 'output' });
      return detail?.norm
        ? buildNorm(detail.norm, h(context.trace.layerCount), 'n', [{ kind: 'norm', layer: null }])
        : null;
    }
    case 'output': {
      const detail = get<OutputDetail>(context, { kind: 'output' });
      return detail ? buildOutput(context, detail) : null;
    }
    case 'logit': {
      const detail = get<OutputDetail>(context, { kind: 'output' });
      const id = context.trace.next?.[scope.rank]?.id ?? 0;
      const row = get<WeightSlice>(context, {
        kind: 'weights',
        layer: -1,
        matrix: 'unembed',
        index: id,
        axis: 'row',
      });
      return detail && row ? buildLogit(context, detail, scope.rank, row) : null;
    }
    case 'weighted': {
      const row = get<WeightSlice>(context, {
        kind: 'weights',
        layer: scope.layer,
        matrix: scope.matrix,
        index: scope.index,
        axis: 'row',
      });
      return row ? buildWeighted(context, scope, row) : null;
    }
    default:
      break;
  }
  const detail = layerOf(scope.layer);
  if (!detail) return null;
  switch (scope.kind) {
    case 'layer':
      return buildLayer(context, detail);
    case 'norm': {
      const norm = detail.norms[scope.role];
      if (!norm) return null;
      const names: Record<NormRole, [string, string]> = {
        attention: [h(scope.layer), 'x'],
        mlp: [detail.style === 'parallel' ? h(scope.layer) : 's', 'y'],
        attentionOut: detail.style === 'post' ? ['s', 's′'] : ['a', 'a′'],
        mlpOut: detail.style === 'post' ? ['t', h(scope.layer + 1)] : ['m', 'm′'],
      };
      const [from, to] = names[scope.role];
      return buildNorm(
        norm,
        from,
        to,
        [{ kind: 'norm', layer: scope.layer, role: vizRole(scope.role) }],
        detail.dtype,
      );
    }
    case 'attention':
      return detail.attention ? buildAttention(context, detail) : null;
    case 'head':
      return detail.attention ? buildHead(context, detail, scope.head) : null;
    case 'score':
      return detail.attention ? buildScore(context, detail, scope.head, scope.key) : null;
    case 'mix':
      return detail.attention ? buildMix(context, detail, scope.head, scope.dim) : null;
    case 'mlp':
      return detail.mlp ? buildMlp(context, detail) : null;
    case 'neuron': {
      const unit = Math.min(scope.unit, context.intermediate - 1);
      const weights = (matrix: Matrix, axis: 'row' | 'column') =>
        get<WeightSlice>(context, {
          kind: 'weights',
          layer: scope.layer,
          matrix,
          index: unit,
          axis,
        });
      const up = weights('up', 'row');
      const down = weights('down', 'column');
      const gate = detail.mlp?.gated ? weights('gate', 'row') : undefined;
      if (!detail.mlp || !up || !down || (detail.mlp.gated && !gate)) return null;
      return buildNeuron(context, detail, unit, gate, up, down);
    }
  }
}

/** The pieces of a line as text, for tests and for copying. */
export function lineText(line: L): string {
  return `${line.lead ? `${line.lead} ` : ''}${line.pieces.map((piece: Piece<Z>) => (typeof piece === 'string' ? piece : piece.text)).join('')}`;
}
