import {
  LOCAL_RESPONSE,
  NORM_EPSILON,
  SCALED_TANH,
  type Activation,
  type NetworkSpec,
  type NetworkWeights,
  type PassStep,
} from '@trainloss/models';
import {
  texChain,
  texNumber,
  texPercent,
  texSteps,
  texTerm,
  texText,
  texToken,
  texVector,
  type CalcLine,
} from '../calc/tex';
import {
  convUnit,
  denseUnit,
  normUnit,
  poolUnit,
  topTerms,
  type Term,
  type WeightedSum,
} from './calc';
import { formatValue } from './colors';

/**
 * The calculation behind one value of a network's pass, a step to a line, as TeX. Each
 * is rebuilt from the step's input and the weights, and checked against the value the
 * pass recorded.
 */

/** Where in a step's output a value sits. */
export interface UnitPick {
  channel: number;
  /** Row and column within a map, or the position in a sequence. */
  y: number;
  x: number;
}

export interface UnitCalc {
  title: string;
  lines: CalcLine[];
}

/** Products shown one by one; the rest are added up into one term. */
const SHOWN_TERMS = 5;
/** Window values written out for pooling. */
const SHOWN_WINDOW = 9;

const close = (a: number, b: number) => Math.abs(a - b) <= 1e-3 * Math.max(1, Math.abs(b));

function activationName(activation: Activation | undefined): string | null {
  switch (activation) {
    case 'relu':
      return 'ReLU';
    case 'sigmoid':
      return 'the sigmoid';
    case 'tanh':
      return 'tanh';
    case 'scaled-tanh':
      return 'the scaled tanh';
    case 'gelu':
      return 'GELU';
    case 'threshold':
      return 'the threshold';
    default:
      return null;
  }
}

/** The activation applied to z, with the numbers put in. Null for none. */
export function activationLine(
  activation: Activation | undefined,
  z: number,
  y: number,
): CalcLine | null {
  const at = texNumber(z);
  const out = texNumber(y);
  switch (activation) {
    case 'relu':
      return {
        tex: `y = \\max(0,\\, z) = \\max(0,\\, ${at}) = ${out}`,
        note: 'ReLU keeps a positive z and turns a negative one into zero.',
      };
    case 'sigmoid':
      return {
        tex: `y = \\frac{1}{1 + e^{-z}} = \\frac{1}{1 + e^{${texNumber(-z)}}} = ${out}`,
        note: 'The sigmoid squashes z into the range from 0 to 1.',
      };
    case 'tanh':
      return {
        tex: `y = \\tanh z = \\tanh(${at}) = ${out}`,
        note: 'tanh squashes z into the range from −1 to 1.',
      };
    case 'scaled-tanh':
      return {
        tex: `y = ${SCALED_TANH.a}\\,\\tanh\\!\\big(\\tfrac{2}{3} z\\big) = ${SCALED_TANH.a}\\,\\tanh(${texNumber(z * SCALED_TANH.s)}) = ${out}`,
        note: `LeCun’s scaled tanh, which runs from −${SCALED_TANH.a} to ${SCALED_TANH.a}.`,
      };
    case 'gelu':
      return {
        tex: `y = z\\,\\Phi(z) = ${texTerm(z)} \\times ${texNumber(z === 0 ? 0.5 : y / z)} = ${out}`,
        note: 'GELU scales z by Φ(z), the chance that a standard normal value is below z.',
      };
    case 'threshold':
      return {
        tex: `y = [\\,z > 0\\,] = [\\,${at} > 0\\,] = ${out}`,
        note: 'The unit fires, giving 1, when z is above zero, and gives 0 otherwise.',
      };
    default:
      return null;
  }
}

/** The largest products of a weighted sum, then the sum. */
function termsLine(
  calc: WeightedSum,
  symbol: string,
  distance: boolean,
  count = SHOWN_TERMS,
): CalcLine {
  const { shown, rest, restCount } = topTerms(calc.terms, count);
  const parts = shown.map((term: Term) =>
    distance
      ? `(${texNumber(term.input)} - ${texTerm(term.weight)})^2`
      : `${texTerm(term.weight)} \\times ${texTerm(term.input)}`,
  );
  if (restCount) parts.push(`\\underbrace{${texTerm(rest)}}_{\\text{${restCount} more}}`);
  const what = distance ? 'squared differences' : 'products w × x';
  return {
    tex: texChain(symbol, parts, texNumber(calc.sum), { perLine: 2 }),
    note: restCount
      ? `The ${shown.length} largest of the ${calc.terms.length} ${what}, by size; the other ${restCount} add up to ${formatValue(rest)}.`
      : `All ${calc.terms.length} ${what}, largest first.`,
  };
}

/** The bias, the activation and the check against the recorded value. */
function finishLines(
  calc: WeightedSum,
  symbol: string,
  recorded: number,
  silenced: boolean,
): CalcLine[] {
  const lines: CalcLine[] = [];
  if (calc.bias !== null) {
    lines.push({
      tex: `z = ${symbol} + b = ${texNumber(calc.sum)} + ${texTerm(calc.bias)} = ${texNumber(calc.z)}`,
      note: 'Then the unit’s bias is added.',
    });
  } else {
    lines.push({ tex: `z = ${symbol} = ${texNumber(calc.z)}`, note: 'This layer has no bias.' });
  }
  const activation = activationLine(calc.activation, calc.z, calc.output);
  if (activation) lines.push(activation);
  lines.push(...checkLines(activation ? calc.output : calc.z, recorded, silenced));
  return lines;
}

/** What the pass recorded, when it differs from the arithmetic or the unit is off. */
function checkLines(computed: number, recorded: number, silenced: boolean): CalcLine[] {
  if (silenced)
    return [
      {
        tex: `y = 0`,
        note: 'This unit is switched off, so the pass sets its output to zero.',
      },
    ];
  if (close(computed, recorded)) return [];
  return [
    {
      tex: `${texText('recorded')}\\; y = ${texNumber(recorded)}`,
      note: 'The value the pass recorded, which differs from the arithmetic above.',
    },
  ];
}

function listed(values: readonly number[]): string {
  return values.map((value) => value + 1).join(', ');
}

function convCalc(
  spec: NetworkSpec,
  step: PassStep,
  weights: NetworkWeights,
  pick: UnitPick,
): UnitCalc {
  const calc = convUnit(spec, step, weights, pick.channel, pick.y, pick.x);
  const [, height, width] = step.output.shape as [number, number, number];
  const recorded = step.output.data[(pick.channel * height + pick.y) * width + pick.x]!;
  const inputMaps = step.input!.shape[0]!;
  const maps =
    calc.maps.length === inputMaps
      ? `all ${inputMaps} input maps`
      : `input maps ${listed(calc.maps)} of ${inputMaps}`;
  const k = calc.kernel;
  const phi = activationName(calc.activation);
  return {
    title: `Map ${pick.channel + 1}, row ${pick.y + 1}, column ${pick.x + 1}`,
    lines: [
      {
        tex: `${phi ? 'y = \\varphi(z),\\quad ' : ''}z = b + \\sum_{m} \\sum_{i,j=1}^{${k}} w_{m,i,j}\\; x_m(${calc.window.y + 1} + i,\\; ${calc.window.x + 1} + j)`,
        note: `Filter ${pick.channel + 1} lays its ${k} × ${k} weights over a window at row ${calc.window.y + 1}, column ${calc.window.x + 1} of ${maps}, and multiplies each value under it by its weight${phi ? `; then ${phi} is applied` : ''}.`,
      },
      termsLine(calc, '\\textstyle\\sum w\\,x', false),
      ...finishLines(calc, '\\textstyle\\sum', recorded, step.silenced.includes(pick.channel)),
    ],
  };
}

function denseCalc(
  spec: NetworkSpec,
  step: PassStep,
  weights: NetworkWeights,
  pick: UnitPick,
  labels: readonly string[] | null,
): UnitCalc {
  const position = step.sequence ? pick.y : 0;
  const unit = pick.channel;
  const calc = denseUnit(spec, step, weights, unit, position);
  const width = step.sequence ? step.output.shape[1]! : step.output.data.length;
  const recorded = step.output.data[position * width + unit]!;
  const name = labels?.[unit] ?? `Unit ${unit + 1}`;
  const title = step.sequence
    ? `${name} at ${step.tokens?.[position] ? `“${step.tokens[position]}”` : `position ${position + 1}`}`
    : name;
  const silenced = step.silenced.includes(unit);
  const inputs = calc.terms.length;
  if (calc.distance) {
    return {
      title,
      lines: [
        {
          tex: `y = \\sum_{i=1}^{${inputs}} (x_i - c_i)^2`,
          note: `An RBF unit measures the squared distance between the ${inputs} inputs and the pattern c it keeps for its class: the closer the input, the smaller y.`,
        },
        termsLine(calc, 'y', true),
        ...checkLines(calc.sum, recorded, silenced),
      ],
    };
  }
  const softmax = calc.activation === 'softmax';
  const phi = activationName(calc.activation);
  const lines: CalcLine[] = [
    {
      tex: `${phi ? 'y = \\varphi(z),\\quad ' : ''}z = b + \\sum_{i=1}^{${inputs}} w_i\\, x_i`,
      note: `${name} has one weight for each of the ${inputs} values coming in${phi ? `; ${phi} is applied to the sum` : ''}${softmax ? '; a softmax over all the outputs turns the sums into probabilities' : ''}.`,
    },
    termsLine(calc, '\\textstyle\\sum w\\,x', false),
  ];
  if (!softmax) {
    lines.push(...finishLines(calc, '\\textstyle\\sum', recorded, silenced));
    return { title, lines };
  }
  lines.push({
    tex:
      calc.bias !== null
        ? `z = \\textstyle\\sum + b = ${texNumber(calc.sum)} + ${texTerm(calc.bias)} = ${texNumber(calc.z)}`
        : `z = \\textstyle\\sum = ${texNumber(calc.z)}`,
    note: calc.bias !== null ? 'Then the unit’s bias is added: its score.' : 'Its score.',
  });
  if (recorded > 0) {
    const lse = calc.z - Math.log(recorded);
    lines.push(
      {
        tex: `\\log \\textstyle\\sum_j e^{z_j} = z - \\ln p = ${texNumber(lse)}`,
        note: `The softmax divides e^z by the sum of e^z over all ${width} outputs; this is the logarithm of that sum.`,
      },
      {
        tex: `p = e^{\\,z - \\log \\sum_j e^{z_j}} = e^{${texNumber(calc.z)} - ${texTerm(lse)}} = ${texPercent(recorded)}`,
        note: `The probability the network gives ${name}.`,
      },
    );
  } else {
    lines.push({
      tex: `p = ${texPercent(recorded)}`,
      note: `The probability the network gives ${name}.`,
    });
  }
  return { title, lines };
}

function poolCalc(
  spec: NetworkSpec,
  step: PassStep,
  weights: NetworkWeights,
  pick: UnitPick,
): UnitCalc {
  const calc = poolUnit(spec, step, weights, pick.channel, pick.y, pick.x);
  const [, height, width] = step.output.shape as [number, number, number];
  const recorded = step.output.data[(pick.channel * height + pick.y) * width + pick.x]!;
  const values = calc.values.filter((entry) => entry.inside).map((entry) => entry.value);
  const shown = values.slice(0, SHOWN_WINDOW).map((value) => texTerm(value));
  const more = values.length > SHOWN_WINDOW ? ', \\dots' : '';
  const window = `${calc.size} × ${calc.size}`;
  const lines: CalcLine[] = [];
  let z = calc.result;
  if (calc.op === 'max') {
    lines.push({
      tex: texChain('y', more ? [...shown, '\\dots'] : shown, texNumber(calc.result), {
        perLine: 5,
        joiner: ',\\, ',
        open: '\\max\\{',
        close: '\\}',
      }),
      note: `Max pooling keeps the largest value in each ${window} window of map ${pick.channel + 1}.`,
    });
  } else if (calc.op === 'average') {
    const total = calc.values.reduce((sum, entry) => sum + entry.value, 0);
    const count = calc.size * calc.size;
    lines.push({
      tex: texChain(
        'y',
        more ? [...shown, '\\dots'] : shown,
        `\\tfrac{${texNumber(total)}}{${count}} = ${texNumber(calc.result)}`,
        { perLine: 5, open: `\\tfrac{1}{${count}}\\,(`, close: ')' },
      ),
      note: `Average pooling takes the mean of each ${window} window of map ${pick.channel + 1}.`,
    });
  } else {
    z = calc.result * calc.coef! + calc.bias!;
    lines.push(
      {
        tex: texChain('s', more ? [...shown, '\\dots'] : shown, texNumber(calc.result), {
          perLine: 5,
        }),
        note: `Subsampling adds up each ${window} window of map ${pick.channel + 1}…`,
      },
      {
        tex: `z = \\beta s + b = ${texTerm(calc.coef!)} \\times ${texTerm(calc.result)} + ${texTerm(calc.bias!)} = ${texNumber(z)}`,
        note: '…then scales the sum by the map’s trained coefficient β and adds its trained bias.',
      },
    );
  }
  const activation = activationLine(calc.activation, z, calc.output);
  if (activation) lines.push(activation);
  lines.push(...checkLines(calc.output, recorded, step.silenced.includes(pick.channel)));
  return { title: `Map ${pick.channel + 1}, row ${pick.y + 1}, column ${pick.x + 1}`, lines };
}

function normCalc(
  spec: NetworkSpec,
  step: PassStep,
  weights: NetworkWeights,
  pick: UnitPick,
): UnitCalc {
  const input = step.input!;
  const maps = input.shape.length === 3 && !step.sequence;
  let channel: number;
  let index: number;
  let at: number;
  let title: string;
  if (maps) {
    const [, height, width] = input.shape as [number, number, number];
    channel = pick.channel;
    index = pick.y * width + pick.x;
    at = (channel * height + pick.y) * width + pick.x;
    title = `Map ${channel + 1}, row ${pick.y + 1}, column ${pick.x + 1}`;
  } else if (step.sequence) {
    const width = input.shape[1]!;
    channel = pick.y;
    index = pick.channel;
    at = pick.y * width + pick.channel;
    title = `Value ${index + 1} at ${step.tokens?.[pick.y] ? `“${step.tokens[pick.y]}”` : `position ${pick.y + 1}`}`;
  } else {
    channel = 0;
    index = pick.channel;
    at = pick.channel;
    title = `Unit ${index + 1}`;
  }
  const calc = normUnit(spec, step, weights, channel, index);
  const recorded = step.output.data[at]!;
  const layer = spec.layers[step.layer]!;
  const activation = layer.kind === 'norm' ? layer.activation : undefined;
  const lines: CalcLine[] = [];
  if (calc.op === 'local-response') {
    const squares = calc.neighbours.reduce((sum, entry) => sum + entry.value ** 2, 0);
    const { k, alpha, beta } = LOCAL_RESPONSE;
    lines.push(
      {
        tex: texChain(
          'S = \\sum_{j} x_j^2',
          calc.neighbours.map((entry) => `${texTerm(entry.value)}^2`),
          texNumber(squares),
        ),
        note: `The squares of the values at the same place in maps ${listed(calc.neighbours.map((entry) => entry.map))}.`,
      },
      {
        tex: `y = \\frac{x}{(k + \\alpha S)^{\\beta}} = \\frac{${texNumber(calc.input)}}{(${k} + ${texNumber(alpha)} \\times ${texNumber(squares)})^{${beta}}} = ${texNumber(calc.output)}`,
        note: 'Local response normalization divides each value by the activity of its neighbouring maps at the same place, so strong maps quiet their neighbours.',
      },
    );
  } else {
    const mean = calc.mean ?? 0;
    const variance = calc.variance ?? 0;
    const normalized = (calc.input - mean) / Math.sqrt(variance + NORM_EPSILON);
    const z = normalized * calc.scale! + calc.shift!;
    lines.push(
      {
        tex: `\\mu = ${texNumber(mean)},\\qquad \\sigma^2 = ${texNumber(variance)}`,
        note:
          calc.op === 'batch'
            ? `The mean and variance of map ${channel + 1} over all its positions.`
            : 'The mean and variance of the values at this position.',
      },
      {
        tex: `\\hat{x} = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} = \\frac{${texNumber(calc.input)} - ${texTerm(mean)}}{\\sqrt{${texNumber(variance)} + 10^{-5}}} = ${texNumber(normalized)}`,
        note: 'The value, moved to mean zero and scaled to variance one.',
      },
      {
        tex: `z = \\gamma\\,\\hat{x} + \\beta = ${texTerm(calc.scale!)} \\times ${texTerm(normalized)} + ${texTerm(calc.shift!)} = ${texNumber(z)}`,
        note: 'Then the trained scale γ and shift β for this feature are applied.',
      },
    );
    const line = activationLine(activation, z, calc.output);
    if (line) lines.push(line);
  }
  lines.push(...checkLines(calc.output, recorded, false));
  return { title, lines };
}

function globalPoolCalc(step: PassStep, pick: UnitPick): UnitCalc {
  const input = step.input!;
  const [, height, width] = input.shape as [number, number, number];
  const plane = height * width;
  const values = input.data.subarray(pick.channel * plane, (pick.channel + 1) * plane);
  const total = values.reduce((sum, value) => sum + value, 0);
  return {
    title: `Map ${pick.channel + 1}`,
    lines: [
      {
        tex: `y = \\frac{1}{${height} \\times ${width}} \\sum_{r,c} x(r, c) = \\frac{${texNumber(total)}}{${plane}} = ${texNumber(total / plane)}`,
        note: `The mean of all ${plane} values of map ${pick.channel + 1}.`,
      },
      ...checkLines(total / plane, step.output.data[pick.channel]!, false),
    ],
  };
}

function residualCalc(step: PassStep, pick: UnitPick): UnitCalc {
  const [, height, width] = step.output.shape as [number, number, number];
  const plane = height * width;
  const place = pick.y * width + pick.x;
  const output = step.output.data[pick.channel * plane + place]!;
  const expanded = step.inner.find((stage) => stage.label.includes('expand'))?.tensor;
  const branch =
    expanded && pick.channel < expanded.shape[0]!
      ? expanded.data[pick.channel * plane + place]
      : undefined;
  const input = step.input;
  const identity =
    input !== null && input.shape.every((size, axis) => size === step.output.shape[axis]);
  const shortcut = identity ? input.data[pick.channel * plane + place] : undefined;
  const lines: CalcLine[] = [
    {
      tex: `y = \\max\\big(0,\\; F(x) + s(x)\\big)`,
      note: `The block’s branch F reduces the maps with a 1 × 1 convolution, works on them with a 3 × 3 one and expands them again with a 1 × 1 one; the shortcut s ${identity ? 'is the input itself' : 'projects the input to the new shape'}.`,
    },
  ];
  if (
    branch !== undefined &&
    shortcut !== undefined &&
    close(Math.max(0, branch + shortcut), output)
  ) {
    lines.push({
      tex: `y = \\max(0,\\; ${texNumber(branch)} + ${texTerm(shortcut)}) = ${texNumber(output)}`,
      note: `Map ${pick.channel + 1} at this place: the branch’s value plus the input’s.`,
    });
  } else {
    if (branch !== undefined)
      lines.push({
        tex: `F(x) = ${texNumber(branch)}`,
        note: 'The branch’s value at this place.',
      });
    lines.push({ tex: `y = ${texNumber(output)}`, note: 'The block’s output at this place.' });
  }
  return { title: `Map ${pick.channel + 1}, row ${pick.y + 1}, column ${pick.x + 1}`, lines };
}

function norm(values: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < values.length; i += 1) sum += values[i]! ** 2;
  return Math.sqrt(sum);
}

function sequenceCalc(step: PassStep, pick: UnitPick, kind: string): UnitCalc {
  const [positions, width] = step.output.shape as [number, number];
  const position = Math.min(pick.y, positions - 1);
  const token = step.tokens?.[position];
  const word = token !== undefined ? texToken(token) : `${position + 1}`;
  const quoted = token !== undefined ? `“${token}”` : `position ${position + 1}`;
  const row = step.output.data.subarray(position * width, (position + 1) * width);
  const lines: CalcLine[] = [];
  const gates = step.gates;
  if (kind === 'embedding') {
    lines.push({
      tex: `x_t = E_{${word}} = ${texVector(row, width)}`,
      note: `${quoted} picks its row of the embedding table: ${width} numbers that stand for it.`,
    });
  } else if (gates && gates.units > 0) {
    const units = gates.units;
    const unit = Math.min(pick.channel, units - 1);
    const perPosition = gates.values.length / positions;
    const gate = (index: number) => gates.values[position * perPosition + index * units + unit]!;
    const h = row[unit]!;
    const startsFrom = gates.startedFrom
      ? `the state ${gates.startedFrom} handed over`
      : 'zero, at the start';
    const before = position > 0;
    const hBefore = before ? step.output.data[(position - 1) * width + unit]! : null;
    if (gates.cell === 'lstm') {
      const [i, f, g, o] = [gate(0), gate(1), gate(2), gate(3)];
      const c = gates.cells ? gates.cells[position * units + unit]! : null;
      const cBefore =
        before && gates.cells
          ? gates.cells[(position - 1) * units + unit]!
          : gates.startedFrom
            ? null
            : 0;
      lines.push(
        {
          tex: `\\begin{aligned} i &= \\sigma(\\cdot) = ${texNumber(i)}, & f &= \\sigma(\\cdot) = ${texNumber(f)}, \\\\ g &= \\tanh(\\cdot) = ${texNumber(g)}, & o &= \\sigma(\\cdot) = ${texNumber(o)} \\end{aligned}`,
          note: `Cell ${unit + 1} reading ${quoted}: four gates, each a weighted sum of the word and the previous output h, squashed. f says how much of the old memory to keep, i how much of the new candidate g to add, o how much to let out.`,
        },
        {
          tex: texSteps('c_t', [
            'f\\,c_{t-1} + i\\,g',
            cBefore === null
              ? `${texNumber(f)}\\,c_{t-1} + ${texTerm(i)} \\times ${texTerm(g)}`
              : `${texTerm(f)} \\times ${texTerm(cBefore)} + ${texTerm(i)} \\times ${texTerm(g)}`,
            ...(c !== null ? [texNumber(c)] : []),
          ]),
          note: before
            ? 'The cell’s memory: the old memory, partly kept, plus the part of the candidate let in.'
            : `The cell’s memory. Before the first word it is ${startsFrom}.`,
        },
      );
      if (c !== null)
        lines.push({
          tex: `h_t = o \\tanh c_t = ${texTerm(o)} \\times \\tanh(${texNumber(c)}) = ${texNumber(h)}`,
          note: 'What the cell outputs, and passes on to the next word.',
        });
    } else if (gates.cell === 'gru') {
      const [r, z, n] = [gate(0), gate(1), gate(2)];
      lines.push(
        {
          tex: `\\begin{aligned} r &= \\sigma(\\cdot) = ${texNumber(r)}, & z &= \\sigma(\\cdot) = ${texNumber(z)}, \\\\ n &= \\tanh(\\cdot) = ${texNumber(n)} \\end{aligned}`,
          note: `Unit ${unit + 1} reading ${quoted}: r says how much of the previous output the candidate n reads, z how much of the previous output to keep.`,
        },
        {
          tex: texSteps('h_t', [
            '(1 - z)\\,n + z\\,h_{t-1}',
            hBefore === null && gates.startedFrom
              ? `${texNumber(1 - z)} \\times ${texTerm(n)} + ${texTerm(z)}\\,h_{t-1}`
              : `${texNumber(1 - z)} \\times ${texTerm(n)} + ${texTerm(z)} \\times ${texTerm(hBefore ?? 0)}`,
            texNumber(h),
          ]),
          note: before
            ? 'The new output mixes the candidate and the previous output.'
            : `The new output mixes the candidate and the previous output, which before the first word is ${startsFrom}.`,
        },
      );
    } else {
      lines.push({
        tex: `h_t = \\tanh(W x_t + U h_{t-1} + b) = ${texNumber(h)}`,
        note: `Unit ${unit + 1} reading ${quoted}: a weighted sum of the word and the previous output, squashed by tanh.`,
      });
    }
  }
  for (const attention of step.attention) {
    const { heads, keys, queries } = attention;
    const query = Math.min(position, queries.length - 1);
    const shares = keys.map((key, index) => {
      let sum = 0;
      for (let head = 0; head < heads; head += 1)
        sum += attention.values[(head * queries.length + query) * keys.length + index]!;
      return { key, share: sum / heads };
    });
    const top = shares
      .slice()
      .sort((a, b) => b.share - a.share)
      .slice(0, 4);
    const off = step.silenced.length
      ? ` Heads ${listed(step.silenced)} are switched off and add nothing.`
      : '';
    lines.push({
      tex: texChain('\\overline{\\textstyle\\sum_j p_{t,j}\\, v_j}', [
        ...top.map((entry) => `${texNumber(entry.share, 2)}\\,v_{${texToken(entry.key)}}`),
        ...(shares.length > top.length ? ['\\dots'] : []),
      ]),
      note: `${attention.label}: each of the ${heads} heads compares ${quoted}’s query with every key (a dot product over √d), turns the scores into shares with a softmax and takes that share of each value. These are the largest shares, averaged over the heads.${off}`,
    });
  }
  lines.push(
    {
      tex: `h_t = ${texVector(row, width)}`,
      note: `The ${width} numbers for ${quoted} after this step.`,
    },
    { tex: `\\lVert h_t \\rVert = ${texNumber(norm(row))}`, note: 'Their length.' },
  );
  return { title: quoted, lines };
}

/**
 * How one value of a step is calculated, or null for steps with nothing to work out,
 * such as the input.
 */
export function unitCalc(
  spec: NetworkSpec,
  step: PassStep,
  weights: NetworkWeights,
  pick: UnitPick,
  labels: readonly string[] | null,
): UnitCalc | null {
  const layer = spec.layers[step.layer];
  if (!layer || !step.input) return null;
  if (step.skipped) {
    return {
      title: step.title,
      lines: [{ tex: 'y = x', note: 'This step is skipped: its output is its input, unchanged.' }],
    };
  }
  switch (layer.kind) {
    case 'conv':
      return convCalc(spec, step, weights, pick);
    case 'dense':
      return denseCalc(spec, step, weights, pick, labels);
    case 'pool':
      return poolCalc(spec, step, weights, pick);
    case 'norm':
      return normCalc(spec, step, weights, pick);
    case 'global-pool':
      return globalPoolCalc(step, pick);
    case 'residual':
      return residualCalc(step, pick);
    case 'embedding':
    case 'recurrent':
    case 'transformer':
      return step.output.shape.length === 2 ? sequenceCalc(step, pick, layer.kind) : null;
    default:
      return null;
  }
}
