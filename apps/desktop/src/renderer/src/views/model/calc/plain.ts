/**
 * Calculations written out in plain numbers: what goes in, then one step at a time the
 * notation with the actual numbers put in and what it comes to. Every number is shown;
 * nothing is cut short. A number that is itself worked out from others can be opened
 * into its own calculation, which is how a reader goes from a layer down to one unit.
 */

/** A number, or a name, that opens the calculation behind it. */
export interface Opener<Z> {
  text: string;
  open: Z;
}

export type Piece<Z> = string | Opener<Z>;

/**
 * One line of a step. The first line of a step names what is worked out; the lines after
 * it continue with "=" and the last one gives the result with "=>".
 */
export interface Line<Z> {
  lead: '' | '=' | '=>';
  pieces: Piece<Z>[];
}

export interface Step<Z> {
  title: string;
  lines: Line<Z>[];
  /** Why the step is done, in a sentence or two. */
  why: string;
  /** The general rule the step applies, in symbols. */
  formula: string;
  /** The part of the model this step opens into, when it has one. */
  open?: { target: Z; label: string };
  /**
   * Steps in a row with the same group name, such as a model's layers, are listed as one
   * row named after the group, with a button for each step showing its label. A value is
   * written under the step's button, and the value's name before the first of them.
   */
  group?: { name: string; label: string; value?: string; valueName?: string };
}

export interface Calc<Z> {
  input: Line<Z>[];
  steps: Step<Z>[];
  output: Line<Z>[];
  /** Said when the numbers do not reproduce what the model computed. */
  warning?: string | null;
}

export const MINUS = '−';

const SUPERSCRIPT: Record<string, string> = {
  '-': '⁻',
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
};

function superscript(text: string): string {
  return Array.from(text, (character) => SUPERSCRIPT[character] ?? character).join('');
}

/**
 * A number with four significant digits, a true minus sign and no trailing zeros. Very
 * large and very small numbers are written as a power of ten.
 */
export function num(value: number, digits = 4): string {
  if (Number.isNaN(value)) return 'NaN';
  if (!Number.isFinite(value)) return value > 0 ? '∞' : `${MINUS}∞`;
  if (value === 0) return '0';
  const magnitude = Math.abs(value);
  let text: string;
  if (magnitude >= 1e6 || magnitude < 1e-4) {
    const [mantissa, exponent] = value.toExponential(digits - 1).split('e');
    const trimmed = mantissa!.replace(/\.?0+$/, '');
    text = `${trimmed}×10${superscript(String(Number(exponent)))}`;
  } else {
    text = value.toPrecision(digits);
    if (text.includes('e')) text = String(Number(text));
    if (text.includes('.')) text = text.replace(/\.?0+$/, '');
  }
  return text.replace('-', MINUS);
}

/** A number in brackets when it is negative, for sums and products. */
export function term(value: number, digits = 4): string {
  const text = num(value, digits);
  return value < 0 ? `(${text})` : text;
}

/** Numbers in square brackets, every one of them. */
export function list(values: ArrayLike<number>, digits = 4): string {
  const parts: string[] = [];
  for (let i = 0; i < values.length; i += 1) parts.push(num(values[i]!, digits));
  return `[${parts.join(', ')}]`;
}

/**
 * A vector as pieces, where each number may open its own calculation. Without openers it
 * is one piece of text.
 */
export function vector<Z>(
  values: ArrayLike<number>,
  opener?: (index: number) => { open: Z } | null,
): Piece<Z>[] {
  if (!opener) return [list(values)];
  const pieces: Piece<Z>[] = ['['];
  for (let i = 0; i < values.length; i += 1) {
    if (i > 0) pieces.push(', ');
    const target = opener(i);
    const text = num(values[i]!);
    pieces.push(target ? { text, open: target.open } : text);
  }
  pieces.push(']');
  return pieces;
}

/** Terms joined by plus signs, negative ones in brackets: "a + (−b) + c". */
export function sum(values: ArrayLike<number>): string {
  const parts: string[] = [];
  for (let i = 0; i < values.length; i += 1) parts.push(term(values[i]!));
  return parts.join(' + ');
}

/** Each pair written as "a × b", joined by plus signs. */
export function products(a: ArrayLike<number>, b: ArrayLike<number>): string {
  const parts: string[] = [];
  for (let i = 0; i < a.length; i += 1) parts.push(`${term(a[i]!)} × ${term(b[i]!)}`);
  return parts.join(' + ');
}

/** Each pair of two vectors written with an operator: "[a₁ + b₁, a₂ + b₂, …]". */
export function pairs(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  operator: string,
  format: (value: number) => string = term,
): string {
  const parts: string[] = [];
  for (let i = 0; i < a.length; i += 1) parts.push(`${format(a[i]!)} ${operator} ${term(b[i]!)}`);
  return `[${parts.join(', ')}]`;
}

/** Each number of a vector written through a template: "[f(a₁), f(a₂), …]". */
export function each(
  values: ArrayLike<number>,
  write: (value: number, index: number) => string,
): string {
  const parts: string[] = [];
  for (let i = 0; i < values.length; i += 1) parts.push(write(values[i]!, i));
  return `[${parts.join(', ')}]`;
}

/** The sum of the numbers, added in double precision. */
export function total(values: ArrayLike<number>): number {
  let result = 0;
  for (let i = 0; i < values.length; i += 1) result += values[i]!;
  return result;
}

/** The dot product of two vectors, in double precision. */
export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let result = 0;
  for (let i = 0; i < a.length; i += 1) result += a[i]! * b[i]!;
  return result;
}

/** A count with thousands separators. */
export function count(value: number): string {
  return value.toLocaleString('en-US');
}

/** Whether two numbers agree to the rounding a calculation shows. */
export function agrees(a: number, b: number, tolerance = 2e-3): boolean {
  return Math.abs(a - b) <= tolerance * Math.max(1, Math.abs(a), Math.abs(b));
}
