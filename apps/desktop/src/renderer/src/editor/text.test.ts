import { describe, expect, it } from 'vitest';
import { lineEnding, withLineEnding } from './text';

describe('line endings', () => {
  it('detects the ending from the first line break', () => {
    expect(lineEnding('a\r\nb\r\n')).toBe('\r\n');
    expect(lineEnding('a\nb\r\n')).toBe('\n');
    expect(lineEnding('one line')).toBe('\n');
  });

  it('converts editor text back to the file ending', () => {
    expect(withLineEnding('a\nb\n', '\r\n')).toBe('a\r\nb\r\n');
    expect(withLineEnding('a\nb\n', '\n')).toBe('a\nb\n');
  });
});
