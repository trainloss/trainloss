import { describe, expect, it } from 'vitest';
import { amountOf, usualChoice } from './amounts';

const MB = 1e6;
const GB = 1e9;

describe('usualChoice', () => {
  it('takes all of a dataset of ordinary size', () => {
    const splits = [
      { name: 'train', files: [250 * MB, 250 * MB] },
      { name: 'test', files: [300 * MB] },
    ];
    expect(usualChoice(splits)).toEqual([
      { name: 'train', taken: true, files: 2 },
      { name: 'test', taken: true, files: 1 },
    ]);
  });

  it('takes the first files of a large one, with its small validation split', () => {
    const splits = [
      { name: 'train', files: Array.from({ length: 40 }, () => 0.9 * GB) },
      { name: 'validation', files: [12 * MB] },
      { name: 'extra', files: [3 * GB] },
    ];
    expect(usualChoice(splits)).toEqual([
      { name: 'train', taken: true, files: 2 },
      { name: 'validation', taken: true, files: 1 },
      // Even the first file is over the limit, but one is the least there is to take.
      { name: 'extra', taken: false, files: 1 },
    ]);
  });
});

describe('amountOf', () => {
  const split = { name: 'train', rows: 1000, bytes: 0 };

  it('counts the rows of whole splits, and estimates those of a part', () => {
    const sizes = [600, 200, 200];
    const choice = { name: 'train', taken: true, files: 3 };
    expect(amountOf(choice, sizes, split)).toEqual({ bytes: 1000, rows: 1000, exact: true });
    expect(amountOf({ ...choice, files: 1 }, sizes, split)).toEqual({
      bytes: 600,
      rows: 600,
      exact: false,
    });
    expect(amountOf(choice, sizes, undefined).rows).toBeNull();
  });
});
