import { describe, expect, it } from 'vitest';
import { compactAge, diffRows, splitPath } from './diff';

describe('diffRows', () => {
  it('numbers lines in the old and the new file', () => {
    const rows = diffRows(
      '@@ -3,3 +3,3 @@ def train():\n a\n-b\n+c\n d\n\\ No newline at end of file',
    );
    expect(rows.map((row) => [row.kind, row.old, row.new, row.text])).toEqual([
      ['hunk', null, null, 'def train():'],
      ['context', 3, 3, 'a'],
      ['del', 4, null, 'b'],
      ['add', null, 4, 'c'],
      ['context', 5, 5, 'd'],
      ['note', null, null, 'No newline at end of file'],
    ]);
  });
});

describe('compactAge', () => {
  it('shortens ages', () => {
    const now = Date.parse('2026-12-18T12:00:00Z');
    expect(compactAge('2026-12-18T11:59:30Z', now)).toBe('now');
    expect(compactAge('2026-12-18T11:15:00Z', now)).toBe('45m');
    expect(compactAge('2026-12-16T12:00:00Z', now)).toBe('2d');
    expect(compactAge('2026-10-18T12:00:00Z', now)).toBe('2mo');
  });
});

describe('splitPath', () => {
  it('keeps the folder apart from the name', () => {
    expect(splitPath('src/model/train.py')).toEqual({ name: 'train.py', dir: 'src/model' });
    expect(splitPath('data/')).toEqual({ name: 'data/', dir: '' });
  });
});
