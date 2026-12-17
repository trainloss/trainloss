/** A run of text with the SGR styles in effect for it. */
export interface AnsiSpan {
  text: string;
  color?: string;
  background?: string;
  bold?: boolean;
  dim?: boolean;
  italic?: boolean;
  underline?: boolean;
}

type Style = Omit<AnsiSpan, 'text'>;

const CUBE = [0, 95, 135, 175, 215, 255];

/** A color from the 256-color palette. The first 16 follow the theme. */
function paletteColor(index: number): string | undefined {
  if (!Number.isInteger(index) || index < 0 || index > 255) return undefined;
  if (index < 16) return `var(--ansi-${index})`;
  if (index < 232) {
    const n = index - 16;
    return `rgb(${CUBE[Math.floor(n / 36)]}, ${CUBE[Math.floor(n / 6) % 6]}, ${CUBE[n % 6]})`;
  }
  const gray = 8 + (index - 232) * 10;
  return `rgb(${gray}, ${gray}, ${gray})`;
}

/** Reads an extended color (38 or 48) starting at `codes[i]`. Returns codes consumed. */
function extendedColor(codes: number[], i: number): { color?: string; used: number } {
  if (codes[i + 1] === 5) return { color: paletteColor(codes[i + 2] ?? -1), used: 3 };
  if (codes[i + 1] === 2) {
    const [r, g, b] = [codes[i + 2], codes[i + 3], codes[i + 4]];
    const valid = [r, g, b].every((v) => v !== undefined && v >= 0 && v <= 255);
    return { color: valid ? `rgb(${r}, ${g}, ${b})` : undefined, used: 5 };
  }
  return { used: 1 };
}

function applyCodes(style: Style, codes: number[]): Style {
  const next: Style = { ...style };
  for (let i = 0; i < codes.length; i += 1) {
    const code = codes[i]!;
    if (code === 0) {
      for (const key of Object.keys(next) as (keyof Style)[]) delete next[key];
    } else if (code === 1) next.bold = true;
    else if (code === 2) next.dim = true;
    else if (code === 3) next.italic = true;
    else if (code === 4) next.underline = true;
    else if (code === 22) {
      delete next.bold;
      delete next.dim;
    } else if (code === 23) delete next.italic;
    else if (code === 24) delete next.underline;
    else if (code >= 30 && code <= 37) next.color = paletteColor(code - 30);
    else if (code >= 90 && code <= 97) next.color = paletteColor(code - 90 + 8);
    else if (code === 39) delete next.color;
    else if (code >= 40 && code <= 47) next.background = paletteColor(code - 40);
    else if (code >= 100 && code <= 107) next.background = paletteColor(code - 100 + 8);
    else if (code === 49) delete next.background;
    else if (code === 38 || code === 48) {
      const { color, used } = extendedColor(codes, i);
      if (code === 38) next.color = color;
      else next.background = color;
      i += used - 1;
    }
  }
  for (const key of Object.keys(next) as (keyof Style)[]) {
    if (next[key] === undefined) delete next[key];
  }
  return next;
}

// SGR sequences, other CSI sequences, OSC sequences and two-character escapes.
const ESCAPE =
  // eslint-disable-next-line no-control-regex
  /\x1b\[([0-9;]*)m|\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-_]/g;

/** Splits terminal output into styled spans, dropping escapes other than SGR. */
export function parseAnsi(input: string): AnsiSpan[] {
  const spans: AnsiSpan[] = [];
  let style: Style = {};
  let last = 0;
  const push = (text: string) => {
    if (!text) return;
    const previous = spans[spans.length - 1];
    const { text: _, ...previousStyle } = previous ?? { text: '' };
    if (previous && JSON.stringify(previousStyle) === JSON.stringify(style)) {
      previous.text += text;
    } else {
      spans.push({ text, ...style });
    }
  };
  for (const match of input.matchAll(ESCAPE)) {
    push(input.slice(last, match.index));
    last = match.index + match[0].length;
    if (match[1] !== undefined) {
      const codes = match[1] === '' ? [0] : match[1].split(';').map((part) => Number(part || 0));
      style = applyCodes(style, codes);
    }
  }
  push(input.slice(last));
  return spans;
}

/** Text without any escape sequences. */
export function stripAnsi(input: string): string {
  return input.replace(ESCAPE, '');
}
