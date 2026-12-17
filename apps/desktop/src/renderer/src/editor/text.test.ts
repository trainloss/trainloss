import { describe, expect, it } from 'vitest';
import { lineEnding, minimalChange, normalizeLineEndings, withLineEnding } from './text';

describe('line endings', () => {
  it('detects the ending from the first line break', () => {
    expect(lineEnding('a\r\nb\r\n')).toBe('\r\n');
    expect(lineEnding('a\nb\r\n')).toBe('\n');
    expect(lineEnding('one line')).toBe('\n');
  });

  it('converts editor text back to the file ending', () => {
    expect(withLineEnding('a\nb\n', '\r\n')).toBe('a\r\nb\r\n');
    expect(withLineEnding('a\nb\n', '\n')).toBe('a\nb\n');
    expect(normalizeLineEndings('a\r\nb\rc\n')).toBe('a\nb\nc\n');
  });
});

describe('minimalChange', () => {
  it('replaces only the part that differs', () => {
    expect(minimalChange('lr = 1e-3\nsteps = 100\n', 'lr = 3e-4\nsteps = 100\n')).toEqual({
      from: 5,
      to: 9,
      insert: '3e-4',
    });
  });

  it('handles insertions, deletions and equal text', () => {
    expect(minimalChange('ab', 'axb')).toEqual({ from: 1, to: 1, insert: 'x' });
    expect(minimalChange('axb', 'ab')).toEqual({ from: 1, to: 2, insert: '' });
    expect(minimalChange('aa', 'aaa')).toEqual({ from: 2, to: 2, insert: 'a' });
    expect(minimalChange('same', 'same')).toBeNull();
  });

  it('produces text equal to the target', () => {
    const before = 'import torch\n\nmodel = Model()\n';
    const after = 'import torch\nimport math\n\nmodel = Model(dim=512)\n';
    const change = minimalChange(before, after)!;
    expect(before.slice(0, change.from) + change.insert + before.slice(change.to)).toBe(after);
  });
});
