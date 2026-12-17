import { describe, expect, it } from 'vitest';
import { DOCUMENTED_DATASETS, formatDatasetSize } from '../src/datasets';

describe('documented datasets', () => {
  it('have unique Hub repositories', () => {
    const ids = DOCUMENTED_DATASETS.map((dataset) => dataset.id);
    expect(new Set(ids).size).toBe(ids.length);
  });

  // The sources round their totals, so the parts may differ from them by a little.
  it.each(DOCUMENTED_DATASETS.map((dataset) => [dataset.name, dataset] as const))(
    '%s components add up to the stated total',
    (_name, dataset) => {
      const sum = dataset.components.reduce((total, part) => total + part.size, 0);
      expect(Math.abs(sum - dataset.total) / dataset.total).toBeLessThan(0.02);
    },
  );

  it('lists the Pile mixture weights in full', () => {
    const pile = DOCUMENTED_DATASETS.find((dataset) => dataset.id === 'EleutherAI/pile')!;
    expect(pile.components).toHaveLength(22);
    const weights = pile.components.reduce((total, part) => total + (part.weight ?? 0), 0);
    expect(weights).toBeCloseTo(1, 2);
  });
});

describe('formatDatasetSize', () => {
  it('keeps the source unit', () => {
    expect(formatDatasetSize(1.2e12, 'tokens')).toBe('1.2T tokens');
    expect(formatDatasetSize(2308.5e9, 'tokens')).toBe('2.31T tokens');
    expect(formatDatasetSize(220e9, 'tokens')).toBe('220B tokens');
    expect(formatDatasetSize(825.18, 'GiB')).toBe('825.18 GiB');
    expect(formatDatasetSize(8_013_769, 'documents')).toBe('8.01M documents');
    expect(formatDatasetSize(28e9, 'tokens')).toBe('28B tokens');
  });
});
