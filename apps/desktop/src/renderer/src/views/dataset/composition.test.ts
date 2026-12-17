import { DOCUMENTED_DATASETS } from '@trainloss/models';
import { describe, expect, it } from 'vitest';
import { catalogSource, compositionRows, documentedDataset } from './composition';

describe('compositionRows', () => {
  it('sorts by size and gives shares that sum to one', () => {
    const pile = DOCUMENTED_DATASETS.find((dataset) => dataset.id === 'EleutherAI/pile')!;
    const rows = compositionRows(pile);
    expect(rows[0]!.name).toBe('Pile-CC');
    expect(rows.map((row) => row.size)).toEqual(
      [...rows.map((row) => row.size)].sort((a, b) => b - a),
    );
    expect(rows.reduce((total, row) => total + row.share, 0)).toBeCloseTo(1);
  });
});

describe('documentedDataset', () => {
  it('finds catalog entries by source', () => {
    expect(documentedDataset(catalogSource('allenai/dolma'))?.name).toBe('Dolma v1.7');
    expect(documentedDataset('C:/data/train.jsonl')).toBeUndefined();
  });
});
