import { describe, expect, it } from 'vitest';
import { arxivPaper, isPaperRef, paperKey, parsePaperKey } from './papers';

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

  it('names papers on arXiv by their number, and built-in ones as before', () => {
    const ref = { kind: 'arxiv', id: '2305.07759' } as const;
    expect(paperKey(ref)).toBe('arxiv:2305.07759');
    for (const key of ['arxiv:2305.07759', '2305.07759', 'arXiv:2305.07759v2']) {
      expect(parsePaperKey(key), key).toEqual(ref);
    }
    // One paper keeps one name, and so one copy on the disk.
    expect(parsePaperKey('1706.03762')).toEqual({ kind: 'builtin', id: 'vaswani-2017' });
    expect(arxivPaper('1706.03762')).toEqual({ kind: 'builtin', id: 'vaswani-2017' });
  });

  it('checks references sent from the window', () => {
    expect(isPaperRef({ kind: 'builtin', id: 'vaswani-2017' })).toBe(true);
    expect(isPaperRef({ kind: 'custom', model: 'small-lm', id: 'smith-2026' })).toBe(true);
    expect(isPaperRef({ kind: 'custom', id: 'smith-2026' })).toBe(false);
    expect(isPaperRef({ kind: 'builtin', id: '../x' })).toBe(false);
    expect(isPaperRef({ kind: 'file', id: 'x' })).toBe(false);
    expect(isPaperRef({ kind: 'arxiv', id: '2305.07759' })).toBe(true);
    expect(isPaperRef({ kind: 'arxiv', id: '../2305.07759' })).toBe(false);
    expect(isPaperRef(null)).toBe(false);
  });
});
