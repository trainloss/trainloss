import { broadcast } from './broadcast';

const MAX_LINES = 2000;
const lines: string[] = [];

/** Appends lines to the Output panel. */
export function appendOutput(text: string): void {
  const added = text
    .replace(/\r\n/g, '\n')
    .split('\n')
    .filter((line, index, all) => line.length > 0 || index < all.length - 1);
  if (added.length === 0) return;
  lines.push(...added);
  if (lines.length > MAX_LINES) lines.splice(0, lines.length - MAX_LINES);
  broadcast('output:append', { lines: added });
}

export function outputHistory(): string[] {
  return [...lines];
}
