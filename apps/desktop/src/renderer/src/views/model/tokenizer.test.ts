import { describe, expect, it } from 'vitest';
import { preTokenIndex, utf8Hex, type TokenizerTrace, type TraceToken } from './tokenizer';

const token = (start: number | null, end: number | null): TraceToken => ({
  id: 0,
  piece: '',
  text: '',
  start,
  end,
  special: false,
});

describe('preTokenIndex', () => {
  const trace: TokenizerTrace = {
    model: 'BPE',
    vocabSize: 10,
    normalized: 'ab cd',
    preTokens: [
      { text: 'ab', start: 0, end: 2 },
      { text: 'Ġcd', start: 2, end: 5 },
    ],
    tokens: [],
    merges: null,
  };

  it('finds the pre-token that holds a token by its first character', () => {
    expect(preTokenIndex(trace, token(0, 1))).toBe(0);
    expect(preTokenIndex(trace, token(3, 5))).toBe(1);
  });

  it('returns null without offsets or pre-tokens', () => {
    expect(preTokenIndex(trace, token(null, null))).toBeNull();
    expect(preTokenIndex({ ...trace, preTokens: null }, token(0, 1))).toBeNull();
    expect(preTokenIndex(trace, token(9, 10))).toBeNull();
  });
});

describe('utf8Hex', () => {
  it('lists bytes, including multi-byte characters', () => {
    expect(utf8Hex(' a')).toBe('20 61');
    expect(utf8Hex('é')).toBe('c3 a9');
    expect(utf8Hex('')).toBe('');
  });
});
