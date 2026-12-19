import { describe, expect, it } from 'vitest';
import { isPaperRef, paperKey, parsePaperKey } from './papers';

describe('paper keys', () => {
  it('round-trips built-in papers and model entry papers', () => {
    for (const ref of [
      { kind: 'builtin', id: 'vaswani-2017' },
      { kind: 'custom', model: 'small-lm', id: 'smith-2026' },
    ] as const) {
      expect(parsePaperKey(paperKey(ref))).toEqual(ref);
    }
    expect(paperKey({ kind: 'custom', model: 'small-lm', id: 'smith-2026' })).toBe(
      'custom:small-lm/smith-2026',
    );
  });

  it('rejects keys that could name a path or are not slugs', () => {
    for (const key of [
      '',
      'Vaswani 2017',
      '../secrets',
      'custom:../x/y',
      'custom:a/b/c',
      'notes.pdf',
    ]) {
      expect(parsePaperKey(key), key).toBeNull();
    }
  });

  it('checks references sent from the window', () => {
    expect(isPaperRef({ kind: 'builtin', id: 'vaswani-2017' })).toBe(true);
    expect(isPaperRef({ kind: 'custom', model: 'small-lm', id: 'smith-2026' })).toBe(true);
    expect(isPaperRef({ kind: 'custom', id: 'smith-2026' })).toBe(false);
    expect(isPaperRef({ kind: 'builtin', id: '../x' })).toBe(false);
    expect(isPaperRef({ kind: 'file', id: 'x' })).toBe(false);
    expect(isPaperRef(null)).toBe(false);
  });
});
