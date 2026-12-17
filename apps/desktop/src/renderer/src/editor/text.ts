export type LineEnding = '\n' | '\r\n';

/** The line ending a file uses, judged by its first line break. */
export function lineEnding(text: string): LineEnding {
  const index = text.indexOf('\n');
  return index > 0 && text[index - 1] === '\r' ? '\r\n' : '\n';
}

/** Editor text uses `\n`; this converts it back to the file's line ending. */
export function withLineEnding(text: string, ending: LineEnding): string {
  return ending === '\n' ? text : text.replace(/\n/g, '\r\n');
}
