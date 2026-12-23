import { describe, expect, it } from 'vitest';
import type { HubModel } from '@shared/hub';
import {
  filterCount,
  inRange,
  languageName,
  noFilters,
  shownModels,
  SIZES,
  sizeValue,
} from './filters';

function model(id: string, changes: Partial<HubModel> = {}): HubModel {
  return {
    id,
    task: null,
    license: null,
    downloads: 0,
    likes: 0,
    updated: null,
    gated: false,
    parameters: null,
    bytes: null,
    type: 'llama',
    weights: 'safetensors',
    quantized: false,
    ...changes,
  };
}

describe('shownModels', () => {
  const models = [
    model('a/runs'),
    model('a/views', { type: 'mamba' }),
    model('a/gguf', { weights: null }),
    model('a/4bit', { quantized: true }),
  ];
  const ids = (list: HubModel[]) => list.map(({ id }) => id);

  it('leaves out what TrainLoss cannot open, and compressed copies', () => {
    expect(ids(shownModels(models, 'opens', 'tiny'))).toEqual(['a/runs', 'a/views']);
    expect(ids(shownModels(models, 'runs', 'tiny'))).toEqual(['a/runs']);
    expect(shownModels(models, 'all', 'tiny')).toHaveLength(4);
  });

  it('shows a format that is asked for by name', () => {
    expect(shownModels(models, 'opens', 'tiny gguf')).toHaveLength(4);
    expect(shownModels(models, 'opens', 'smollm 4-bit')).toHaveLength(4);
    // Asking for models that run still means that.
    expect(ids(shownModels(models, 'runs', 'gguf'))).toEqual(['a/runs']);
  });
});

describe('filters', () => {
  it('counts what is set, the order aside', () => {
    const none = noFilters('models');
    expect(filterCount(none)).toBe(0);
    expect(filterCount({ ...none, sort: 'likes' })).toBe(0);
    expect(filterCount({ ...none, license: 'mit', show: 'runs' })).toBe(2);
  });

  it('finds the menu entry of a range, and what is inside it', () => {
    for (const { value, range } of SIZES) expect(sizeValue(range)).toBe(value);
    expect(sizeValue(null)).toBe('');
    expect(inRange(5, null)).toBe(true);
    expect(inRange(null, [1, 2])).toBe(false);
    expect(inRange(124_000_000, [100_000_000, 500_000_000])).toBe(true);
    expect(inRange(9e9, [8e9, null])).toBe(true);
  });

  it('names languages', () => {
    expect(languageName('mr')).toBe('Marathi');
    expect(languageName('code')).toBe('Code');
    expect(languageName('not a code')).toBe('not a code');
  });
});
