import { describe, expect, it } from 'vitest';
import { pageText, type TextRun } from './read';

/** A run of 10-point text starting at x on the line at y. */
function run(str: string, x: number, y: number, hasEOL = false): TextRun {
  return { str, transform: [10, 0, 0, 10, x, y], width: str.length * 5, hasEOL };
}

describe('page text', () => {
  it('joins runs split inside a word and spaces runs with a gap between them', () => {
    expect(pageText([run('Atten', 0, 700), run('tion', 25, 700), run('is', 50, 700)])).toBe(
      'Attention is',
    );
  });

  it('starts a new line where the baseline moves or a run ends its line', () => {
    expect(
      pageText([run('Abstract', 0, 700, true), run('We propose', 0, 680), run('a model.', 0, 660)]),
    ).toBe('Abstract\nWe propose\na model.');
  });

  it('keeps superscripts on their line and tidies repeated spaces', () => {
    expect(pageText([run('x', 0, 700), run('2', 6, 703), run('  more   text', 20, 700)])).toBe(
      'x2 more text',
    );
  });
});
