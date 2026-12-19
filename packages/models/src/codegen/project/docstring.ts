import { PYTHON_WIDTH } from '../python-format';

/**
 * A module docstring with its paragraphs wrapped to the line width, so a long model name
 * cannot push a line past it. Paragraphs indented four spaces are code and stay as written.
 */
export function moduleDocstring(text: string): string {
  const paragraphs = text.trim().split(/\n\s*\n/);
  const lines: string[] = [];
  paragraphs.forEach((paragraph, index) => {
    if (index) lines.push('');
    if (paragraph.startsWith('    ')) {
      lines.push(...paragraph.split('\n'));
      return;
    }
    let line = index === 0 ? '"""' : '';
    let empty = true;
    for (const word of paragraph.split(/\s+/)) {
      const next = empty ? `${line}${word}` : `${line} ${word}`;
      if (next.length > PYTHON_WIDTH && !empty) {
        lines.push(line);
        line = word;
      } else line = next;
      empty = false;
    }
    lines.push(line);
  });
  if (lines.length === 1 && lines[0]!.length + 3 <= PYTHON_WIDTH) return `${lines[0]}"""`;
  return [...lines, '"""'].join('\n');
}
