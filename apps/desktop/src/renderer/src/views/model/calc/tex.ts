/**
 * Small helpers that write numbers, vectors and text as TeX for KaTeX, so a calculation
 * reads like it would on paper.
 */

/** One step of a calculation: an equation, and a short note on what it does. */
export interface CalcLine {
  tex: string;
  note?: string;
}

const SPECIAL = /[\\{}$&#^_%~]/g;

/** Text inside \text{…}, with TeX's special characters escaped. */
export function texText(text: string): string {
  const escaped = text.replace(SPECIAL, (character) => {
    switch (character) {
      case '\\':
        return '\\textbackslash{}';
      case '~':
        return '\\textasciitilde{}';
      case '^':
        return '\\textasciicircum{}';
      default:
        return `\\${character}`;
    }
  });
  return `\\text{${escaped}}`;
}

/** A token's text in quotes, with spaces and newlines made visible. */
export function texToken(text: string): string {
  const shown = text.replace(/ /g, '·').replace(/\n/g, '⏎') || '∅';
  return texText(`“${shown}”`);
}

/** A number with four significant digits, a true minus sign and no trailing zeros. */
export function texNumber(value: number, digits = 4): string {
  if (!Number.isFinite(value)) {
    if (Number.isNaN(value)) return '\\text{NaN}';
    return value > 0 ? '\\infty' : '-\\infty';
  }
  if (value === 0) return '0';
  const magnitude = Math.abs(value);
  if (magnitude >= 1e5 || magnitude < 1e-4) {
    const [mantissa, exponent] = value.toExponential(digits - 1).split('e');
    const trimmed = mantissa!.replace(/\.?0+$/, '');
    return `${trimmed} \\times 10^{${Number(exponent)}}`;
  }
  let text = value.toPrecision(digits);
  if (text.includes('.')) text = text.replace(/\.?0+$/, '');
  return text;
}

/** A number in brackets when it is negative, for sums and products. */
export function texTerm(value: number, digits = 4): string {
  const text = texNumber(value, digits);
  return value < 0 ? `(${text})` : text;
}

/**
 * A row vector of its first numbers; `total` says how many it has, so a cut vector ends
 * with an ellipsis.
 */
export function texVector(values: ArrayLike<number>, total = values.length, shown = 4): string {
  const count = Math.min(shown, values.length);
  const items = Array.from({ length: count }, (_, i) => texNumber(values[i]!, 3));
  if (total > count) items.push('\\dots');
  return `\\left[\\,${items.join(',\\; ')}\\,\\right]`;
}

/**
 * `left = a + b + c + …`, broken onto lines of `perLine` terms so long sums read down the
 * panel instead of running off it, and ending with `= result` on a line of its own.
 * `open` and `close` wrap the terms, such as `\max\{` and `\}`.
 */
export function texChain(
  left: string,
  terms: readonly string[],
  result?: string,
  { perLine = 3, joiner = ' + ', open = '', close = '' } = {},
): string {
  const rows: string[] = [];
  for (let i = 0; i < terms.length; i += perLine)
    rows.push(terms.slice(i, i + perLine).join(joiner));
  const tail = result === undefined ? '' : ` = ${result}`;
  if (rows.length <= 1) return `${left} = ${open}${rows[0] ?? ''}${close}${tail}`;
  const sign = joiner.trim();
  const lines = rows.map((row, i) => {
    const first = i === 0;
    const final = i === rows.length - 1;
    const text = `${first ? open : ''}${row}${final ? close : sign.startsWith(',') ? ',' : ''}`;
    return first ? `${left} &= ${text}` : `&\\quad ${sign === '+' ? '+ ' : ''}${text}`;
  });
  if (result !== undefined) lines.push(`&= ${result}`);
  return `\\begin{aligned}${lines.join(' \\\\ ')}\\end{aligned}`;
}

/** `left = a = b = c`, one equals sign to a line, as a worked calculation is written. */
export function texSteps(left: string, steps: readonly string[]): string {
  if (steps.length <= 1) return `${left} = ${steps[0] ?? ''}`;
  const lines = steps.map((step, i) => (i === 0 ? `${left} &= ${step}` : `&= ${step}`));
  return `\\begin{aligned}${lines.join(' \\\\ ')}\\end{aligned}`;
}

/** A percentage with up to three significant digits. */
export function texPercent(share: number): string {
  const percent = share * 100;
  const text =
    percent >= 10 ? percent.toFixed(1) : percent >= 1 ? percent.toFixed(2) : percent.toPrecision(2);
  return `${text.includes('.') ? text.replace(/\.?0+$/, '') : text}\\%`;
}
