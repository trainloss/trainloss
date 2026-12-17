import { describe, expect, it } from 'vitest';
import { parseAnsi, stripAnsi } from './ansi';

describe('parseAnsi', () => {
  it('returns plain text as one span', () => {
    expect(parseAnsi('plain')).toEqual([{ text: 'plain' }]);
  });

  it('applies and resets SGR styles', () => {
    expect(parseAnsi('\x1b[1;31mError\x1b[0m: x')).toEqual([
      { text: 'Error', bold: true, color: 'var(--ansi-1)' },
      { text: ': x' },
    ]);
  });

  it('reads bright, 256-color and true-color codes', () => {
    expect(parseAnsi('\x1b[92ma')[0]?.color).toBe('var(--ansi-10)');
    expect(parseAnsi('\x1b[38;5;196ma')[0]?.color).toBe('rgb(255, 0, 0)');
    expect(parseAnsi('\x1b[38;5;244ma')[0]?.color).toBe('rgb(128, 128, 128)');
    expect(parseAnsi('\x1b[48;2;1;2;3ma')[0]?.background).toBe('rgb(1, 2, 3)');
  });

  it('keeps later codes after an extended color', () => {
    expect(parseAnsi('\x1b[38;5;2;1ma')).toEqual([
      { text: 'a', color: 'var(--ansi-2)', bold: true },
    ]);
  });

  it('drops cursor and title sequences', () => {
    expect(parseAnsi('a\x1b[2Kb\x1b]0;title\x07c')).toEqual([{ text: 'abc' }]);
  });

  it('merges neighbours with the same style', () => {
    expect(parseAnsi('\x1b[32ma\x1b[32mb')).toEqual([{ text: 'ab', color: 'var(--ansi-2)' }]);
  });
});

describe('stripAnsi', () => {
  it('removes every escape sequence', () => {
    expect(stripAnsi('\x1b[0;31mZeroDivisionError\x1b[0m')).toBe('ZeroDivisionError');
  });
});
