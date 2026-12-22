import { describe, expect, it } from 'vitest';
import { asTyped, findMatches, matchPoint, matchRuns, searchText } from './find';
import type { TextRun } from './read';

/** Lines of runs, ten units wide per character, twelve units between lines. */
function page(...lines: string[][]) {
  const runs: TextRun[] = lines.flatMap((line, row) => {
    let x = 0;
    return line.map((str, index) => {
      const run = {
        str,
        transform: [10, 0, 0, 10, x, 700 - row * 12],
        width: str.length * 10,
        hasEOL: index === line.length - 1,
      };
      x += run.width;
      return run;
    });
  });
  return searchText(runs);
}

const all = { matchCase: false, wholeWord: false };
const found = (text: ReturnType<typeof page>, query: string, options = all) =>
  findMatches([text], { query, ...options }).map((match) =>
    text.text.slice(match.start, match.end),
  );

describe('findMatches', () => {
  it('finds words across runs and lines', () => {
    const text = page(['Scaled Dot-', 'Product'], ['Attention is', ' all you need']);
    expect(found(text, 'dot-product attention')).toEqual(['Dot-Product Attention']);
    expect(found(text, 'is all')).toEqual(['is all']);
  });

  it('finds a word hyphenated at the end of a line, with and without its hyphen', () => {
    const text = page(['the atten-'], ['tion of a self-'], ['attention layer']);
    expect(found(text, 'attention')).toEqual(['attention', 'attention']);
    expect(found(text, 'self-attention')).toEqual(['selfattention']);
  });

  it('matches what is typed with what is typeset', () => {
    const text = page(['Poincaré’s “long–range” map']);
    expect(asTyped('Poincaré’s')).toBe("Poincare's");
    expect(found(text, `poincare's "long-range"`)).toHaveLength(1);
    expect(found(text, 'Poincaré’s')).toHaveLength(1);
  });

  it('can match case and whole words', () => {
    const text = page(['Loss, loss and lossless.']);
    expect(found(text, 'loss')).toHaveLength(3);
    expect(found(text, 'loss', { matchCase: true, wholeWord: false })).toHaveLength(2);
    expect(found(text, 'loss', { matchCase: false, wholeWord: true })).toEqual(['Loss', 'loss']);
  });

  it('takes signs as they are and finds nothing for a blank query', () => {
    const text = page(['O(n^2) and O(n) [1].']);
    expect(found(text, 'O(n)')).toEqual(['O(n)']);
    expect(found(text, '[1].')).toEqual(['[1].']);
    expect(found(text, '  ')).toEqual([]);
  });

  it('skips pages that are not read yet', () => {
    const text = page(['one']);
    expect(findMatches([null, text], { query: 'one', ...all })).toEqual([
      { page: 2, start: 0, end: 3 },
    ]);
  });
});

describe('where a match is', () => {
  it('names its runs, and leaves out a dropped hyphen', () => {
    const text = page(['the atten-'], ['tion layer']);
    const [match] = findMatches([text], { query: 'attention', ...all });
    expect(matchRuns(text, match!)).toEqual({
      from: { run: 0, offset: 4 },
      to: { run: 1, offset: 4 },
    });
    expect(matchPoint(text, match!)!.y).toBe(700);
  });

  it('starts part of the way into a run', () => {
    const text = page(['ab', 'cdefgh']);
    const [match] = findMatches([text], { query: 'ef', ...all });
    expect(matchPoint(text, match!)).toEqual({ x: 40, y: 700 });
  });
});
