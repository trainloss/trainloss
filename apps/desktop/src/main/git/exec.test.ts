import { describe, expect, it } from 'vitest';
import { firstLine } from './exec';

describe('firstLine', () => {
  it('names the problem and not the warnings before it', () => {
    const output = [
      "warning: in the working copy of 'a.py', LF will be replaced by CRLF the next time Git touches it",
      'error: open("b.bin"): Permission denied',
      'fatal: adding files failed',
    ].join('\r\n');
    expect(firstLine(output)).toBe('open("b.bin"): Permission denied');
  });

  it('leaves out hints and takes what a hook prints', () => {
    expect(firstLine('hint: try again\nRuff found 2 problems\n')).toBe('Ruff found 2 problems');
  });

  it('falls back to a warning when there is nothing else', () => {
    expect(firstLine('warning: nothing to do\n')).toBe('nothing to do');
    expect(firstLine('\n')).toBe('');
  });
});
