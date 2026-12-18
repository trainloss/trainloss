import type { ArchitectureSpec } from '@trainloss/models';
import {
  texChain,
  texNumber,
  texPercent,
  texTerm,
  texToken,
  texVector,
  type CalcLine,
} from '../calc/tex';
import { lensAt, type InferenceTrace } from '../inference';

/**
 * The arithmetic behind each step of a transformer pass, one line per step, from the
 * numbers the trace recorded. Vectors show their first few numbers; lengths and
 * probabilities are exact.
 */

/** What the calculations need to know about the architecture. */
export type CalcSpec = Pick<
  ArchitectureSpec,
  'vocabSize' | 'hiddenSize' | 'position' | 'normPlacement' | 'parallelResidual' | 'heads'
>;

/** A token and how much of its attention goes to it, for the attention line. */
export interface Share {
  text: string;
  share: number;
}

/** Shares a token gives the tokens it reads: one head's, or the mean over the heads. */
export interface AttentionShares {
  shares: Share[];
  /** The head, from 0, or null for the mean over all heads. */
  head: number | null;
}

const SHOWN_DIMS = 4;

function count(value: number): string {
  return value.toLocaleString('en-US');
}

/** The first numbers of a vector stored as [rows, positions, dims]. */
function sampleAt(
  values: Float32Array | null,
  row: number,
  position: number,
  positions: number,
  dims: number,
): Float32Array | null {
  if (!values || !dims) return null;
  const start = (row * positions + position) * dims;
  return values.subarray(start, start + dims);
}

/** The stream's first numbers at a state (0 is the embedding) and position. */
export function streamSample(trace: InferenceTrace, state: number, position: number) {
  return sampleAt(trace.residualSample, state, position, trace.tokens.length, trace.sampleDims);
}

function vector(values: Float32Array | null, total: number): string {
  return values ? texVector(values, total, SHOWN_DIMS) : '\\left[\\,\\dots\\,\\right]';
}

function utf8(text: string): string {
  return Array.from(new TextEncoder().encode(text), (byte) =>
    byte.toString(16).padStart(2, '0'),
  ).join('\\ ');
}

/** How the tokenizer turns a piece of text into the ID the model reads. */
export function tokenCalc(trace: InferenceTrace, position: number, spec: CalcSpec): CalcLine[] {
  const token = trace.tokens[position]!;
  return [
    {
      tex: `${texToken(token.text)} \\;\\to\\; \\texttt{${utf8(token.text) || '\\text{(none)}'}}`,
      note: 'The piece of text as UTF-8 bytes, which is what the tokenizer reads.',
    },
    {
      tex: `\\operatorname{id}\\big(${texToken(token.text)}\\big) = ${token.id}`,
      note: `The piece is one entry in a vocabulary of ${count(spec.vocabSize)} tokens; its row number is the ID.`,
    },
    {
      tex: `\\text{position } t = ${position + 1} \\text{ of } ${trace.tokens.length}`,
      note: 'Where the token sits in the text. The model reads the IDs in this order.',
    },
  ];
}

/** How a token ID becomes the first vector of the stream. */
export function embedCalc(trace: InferenceTrace, position: number, spec: CalcSpec): CalcLine[] {
  const token = trace.tokens[position]!;
  const width = trace.hiddenSize || spec.hiddenSize;
  const dims = trace.sampleDims;
  const embedded = sampleAt(trace.embeddingSample, 0, position, 1, dims);
  const stream = streamSample(trace, 0, position);
  const norm = trace.residualNorms[position]!;
  const lines: CalcLine[] = [
    {
      tex: `E_{${token.id}} = ${vector(embedded ?? stream, width)}`,
      note: `Row ${count(token.id)} of the embedding table, which has ${count(spec.vocabSize)} rows of ${count(width)} numbers. The first ${SHOWN_DIMS} are shown.`,
    },
  ];
  if (embedded && stream) {
    const added = stream.map((value, index) => value - embedded[index]!);
    const same = added.every((value) => Math.abs(value) < 1e-6);
    if (spec.position === 'learned' && !same) {
      lines.push(
        {
          tex: `P_{${position + 1}} = ${vector(added, width)}`,
          note: `The learned position embedding for position ${position + 1}, added so the model knows where the token is.`,
        },
        {
          tex: `h_0 = E_{${token.id}} + P_{${position + 1}} = ${vector(stream, width)}`,
          note: `For example ${texPlain(embedded[0]!)} + ${texPlain(added[0]!)} = ${texPlain(stream[0]!)} in the first place.`,
        },
      );
    } else if (same) {
      lines.push({
        tex: `h_0 = E_{${token.id}}`,
        note:
          spec.position === 'rotary'
            ? 'The row is the stream as it is. Positions enter later, as rotations of the queries and keys inside attention.'
            : 'The row is the stream as it is.',
      });
    } else {
      const scale = embedded[0] ? stream[0]! / embedded[0] : 1;
      lines.push({
        tex: `h_0 = ${texNumber(scale)}\\,E_{${token.id}} = ${vector(stream, width)}`,
        note: 'The model scales the row before the first layer.',
      });
    }
  }
  lines.push({
    tex: `\\lVert h_0 \\rVert = \\sqrt{\\textstyle\\sum_{k=1}^{${width}} h_{0,k}^2} = ${texNumber(norm)}`,
    note: 'The vector’s length, the number shown on the token.',
  });
  return lines;
}

/** Plain numbers for notes, which are not TeX. */
function texPlain(value: number): string {
  return Number(value.toPrecision(3)).toString().replace('-', '−');
}

/** How a layer changes one token's vector. */
export function layerCalc(
  trace: InferenceTrace,
  layer: number,
  position: number,
  spec: CalcSpec,
  attention: AttentionShares | null,
): CalcLine[] {
  const count = trace.tokens.length;
  const width = trace.hiddenSize || spec.hiddenSize;
  const before = streamSample(trace, layer, position);
  const after = streamSample(trace, layer + 1, position);
  const into = `h_{${layer}}`;
  const out = `h_{${layer + 1}}`;
  const token = trace.tokens[position]!;
  const lines: CalcLine[] = [
    {
      tex: `${into} = ${vector(before, width)}, \\quad \\lVert ${into} \\rVert = ${texNumber(trace.residualNorms[layer * count + position]!)}`,
      note: `The stream for ${quoted(token.text)} coming into layer ${layer + 1}.`,
    },
  ];
  const shares = attention?.shares;
  if (shares?.length) {
    const top = shares
      .map((entry, index) => ({ ...entry, index }))
      .filter((entry) => entry.index <= position)
      .sort((a, b) => b.share - a.share)
      .slice(0, 4);
    const terms = top.map((entry) => `${texNumber(entry.share, 2)}\\,v_{${texToken(entry.text)}}`);
    const head = attention?.head ?? null;
    const sum =
      head === null
        ? '\\overline{\\textstyle\\sum_j p_{t,j}\\, v_j}'
        : `\\textstyle\\sum_j p^{(${head + 1})}_{t,j}\\, v_j`;
    lines.push({
      tex: texChain(sum, shares.length > top.length ? [...terms, '\\dots'] : terms),
      note:
        head === null
          ? `Each of the ${spec.heads} heads scores the earlier tokens with q·k/√d and turns the scores into shares with a softmax. Averaged over the heads, these are the largest shares ${quoted(token.text)} takes of each token’s value vector.`
          : `Head ${head + 1} scores the earlier tokens with q·k/√d and turns the scores into shares with a softmax: the largest shares ${quoted(token.text)} takes of each token’s value vector.`,
    });
  }
  const parts = trace.parts;
  if (parts) {
    const dims = trace.sampleDims;
    const attention = sampleAt(parts.attention, layer, position, count, dims);
    const mlp = sampleAt(parts.mlp, layer, position, count, dims);
    const attentionNorm = parts.attentionNorms[layer * count + position]!;
    const mlpNorm = parts.mlpNorms[layer * count + position]!;
    const attentionRule =
      spec.normPlacement === 'output'
        ? `\\operatorname{Norm}(\\operatorname{Attn}(${into}))`
        : `\\operatorname{Attn}(\\operatorname{Norm}(${into}))`;
    const mlpInput = spec.parallelResidual ? into : `${into} + a`;
    const mlpRule =
      spec.normPlacement === 'output'
        ? `\\operatorname{Norm}(\\operatorname{MLP}(${mlpInput}))`
        : `\\operatorname{MLP}(\\operatorname{Norm}(${mlpInput}))`;
    lines.push(
      {
        tex: `a = ${attentionRule} = ${vector(attention, width)}, \\quad \\lVert a \\rVert = ${texNumber(attentionNorm)}`,
        note: 'What attention adds: the value vectors in those shares, through the output projection.',
      },
      {
        tex: `m = ${mlpRule} = ${vector(mlp, width)}, \\quad \\lVert m \\rVert = ${texNumber(mlpNorm)}`,
        note: spec.parallelResidual
          ? 'What the feed-forward network adds. It reads the same input as attention, side by side.'
          : 'What the feed-forward network adds, working on this token alone after attention.',
      },
    );
    if (before && attention && mlp && after) {
      lines.push({
        tex: `${out} = ${into} + a + m: \\quad ${texNumber(before[0]!, 3)} + ${texTerm(attention[0]!, 3)} + ${texTerm(mlp[0]!, 3)} = ${texNumber(after[0]!, 3)}`,
        note: 'Both are added to the stream, number by number. The first number is worked out here.',
      });
    }
  } else {
    lines.push({
      tex: `${out} = \\operatorname{Block}_{${layer + 1}}(${into})`,
      note:
        spec.normPlacement === 'post'
          ? 'This model normalizes after each addition, so the layer’s change cannot be split into attention’s and the MLP’s.'
          : 'The layer’s attention and MLP parts were not recorded separately for this model.',
    });
  }
  lines.push(
    {
      tex: `${out} = ${vector(after, width)}, \\quad \\lVert ${out} \\rVert = ${texNumber(trace.residualNorms[(layer + 1) * count + position]!)}`,
      note: `The stream for ${quoted(token.text)} after layer ${layer + 1}.`,
    },
    {
      tex: `\\lVert ${out} - ${into} \\rVert = ${texNumber(trace.updateNorms[layer * count + position]!)}`,
      note: 'How far the layer moved the token’s vector, the number shown on the token.',
    },
  );
  const lens = trace.lens ? lensAt(trace, position)[layer + 1] : null;
  if (lens && lens.id !== null) {
    lines.push({
      tex: `\\operatorname{softmax}\\big(W_U \\operatorname{Norm}(${out})\\big) \\to ${texToken(lens.text ?? '')}\\;\\; ${texPercent(lens.prob ?? 0)}`,
      note: 'What the model would predict here if it stopped after this layer (a logit lens).',
    });
  }
  return lines;
}

/** How the last token's vector becomes probabilities for the next token. */
export function outputCalc(trace: InferenceTrace, rank: number, spec: CalcSpec): CalcLine[] {
  const next = trace.next ?? [];
  const chosen = next[rank];
  const last = trace.layerCount;
  const lines: CalcLine[] = [
    {
      tex: `z = W_U \\operatorname{Norm}(h_{${last}}) \\in \\mathbb{R}^{${spec.vocabSize}}`,
      note: `The final norm, then one score for every token in the vocabulary, from the stream at the last token, ${quoted(trace.tokens[trace.tokens.length - 1]?.text ?? '')}.`,
    },
  ];
  if (!chosen) return lines;
  const withLogits = next.filter((entry) => typeof entry.logit === 'number');
  if (withLogits.length && typeof chosen.logit === 'number') {
    const shown = withLogits.slice(0, 3);
    if (!shown.includes(chosen)) shown.push(chosen);
    lines.push({
      tex: shown
        .map(
          (entry) =>
            `z_{${texToken(trace.texts.get(entry.id) ?? '')}} = ${texNumber(entry.logit!)}`,
        )
        .join(',\\quad '),
      note: 'The highest scores.',
    });
    const logSum = chosen.logit - Math.log(chosen.prob);
    lines.push(
      {
        tex: `\\log \\textstyle\\sum_j e^{z_j} = ${texNumber(logSum)}`,
        note: `The softmax divides by the sum over all ${count(spec.vocabSize)} tokens; its logarithm is ${texPlain(chosen.logit)} − ln ${texPlain(chosen.prob)}.`,
      },
      {
        tex: `p_{${texToken(trace.texts.get(chosen.id) ?? '')}} = \\dfrac{e^{z_i}}{\\sum_j e^{z_j}} = e^{${texNumber(chosen.logit)} - ${texNumber(logSum)}} = ${texPercent(chosen.prob)}`,
        note:
          rank === 0
            ? 'The most likely next token.'
            : `The next token’s ${ordinal(rank + 1)} choice.`,
      },
    );
  } else {
    lines.push({
      tex: `p = \\operatorname{softmax}(z), \\quad p_{${texToken(trace.texts.get(chosen.id) ?? '')}} = ${texPercent(chosen.prob)}`,
      note: 'Each score is raised to e and divided by the sum over all tokens.',
    });
  }
  return lines;
}

function quoted(text: string): string {
  return `“${text.replace(/ /g, '·').replace(/\n/g, '⏎')}”`;
}

function ordinal(value: number): string {
  const words = [
    'first',
    'second',
    'third',
    'fourth',
    'fifth',
    'sixth',
    'seventh',
    'eighth',
    'ninth',
    'tenth',
  ];
  return words[value - 1] ?? `${value}th`;
}
