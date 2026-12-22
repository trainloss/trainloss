/**
 * Finds formulas in Markdown and LaTeX text, the way Jupyter does: `$…$` in a line, and
 * `$$…$$`, `\[…\]` or an environment such as `align` on lines of their own.
 */

export interface Formula {
  /** The TeX between the delimiters. */
  tex: string;
  /** Set on its own line, centered. */
  display: boolean;
  /** The formula as it was written, delimiters included. */
  source: string;
}

/** Text that no blank line interrupts, as few characters as possible. */
const run = (allowed: string) => String.raw`(?:(?!\n[^\S\n]*\n)(?:\\[\s\S]|${allowed}))+?`;

/**
 * Code and addresses come first, so that a dollar sign in them stays one. A single `$` opens a formula only
 * before a character and closes it only after one and not before a digit: "$5 and $10" are
 * prices.
 */
const PATTERN = new RegExp(
  [
    String.raw`^[ \t>]*(?<fence>\x60{3,}|~{3,})[^\n]*(?:\n[\s\S]*?(?:^[ \t>]*\k<fence>|(?![\s\S]))|(?![\s\S]))`,
    String.raw`(?<!\x60)(?<ticks>\x60+)(?!\x60)(?:(?!\n[^\S\n]*\n)[\s\S])*?(?<!\x60)\k<ticks>(?!\x60)`,
    String.raw`(?:https?://|\]\()[^\s)]*`,
    String.raw`\\\$`,
    String.raw`\$\$(?<block>${run(String.raw`[^$\\]|\$(?!\$)`)})\$\$`,
    String.raw`\$(?![\s$])(?<inline>${run(String.raw`[^$\\]`)})(?<!\s)\$(?!\d)`,
    String.raw`\\\\\[(?<brackets>${run(String.raw`[^\\]`)})\\\\\]`,
    String.raw`^[ \t]*\\\[(?<lines>${run(String.raw`[^\\]`)})\\\][ \t]*$`,
    String.raw`\\{1,2}\((?<parens>${run(String.raw`[^\\\n]`)})\\{1,2}\)`,
    String.raw`(?<environment>\\begin\{(?<name>[a-zA-Z]+\*?)\}${run(String.raw`[^\\]`)}\\end\{\k<name>\})`,
  ].join('|'),
  'gm',
);

/**
 * Takes the formulas out of `text`. `mark` gives what stands in for each one, so that
 * Markdown leaves the underscores, stars and bars in it alone.
 */
export function takeFormulas(
  text: string,
  mark: (index: number) => string,
): { text: string; formulas: Formula[] } {
  const formulas: Formula[] = [];
  const rest = text.replace(PATTERN, (source: string, ...groups: unknown[]) => {
    const found = groups[groups.length - 1] as Record<string, string | undefined>;
    const inline = found['inline'] ?? found['parens'];
    const tex =
      inline ?? found['block'] ?? found['brackets'] ?? found['lines'] ?? found['environment'];
    if (tex === undefined) return source;
    formulas.push({ tex: tex.trim(), display: inline === undefined, source: source.trim() });
    return mark(formulas.length - 1);
  });
  return { text: rest, formulas };
}
