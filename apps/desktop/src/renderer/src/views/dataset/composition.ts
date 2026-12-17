import { DOCUMENTED_DATASETS, type DocumentedDataset } from '@trainloss/models';

export const CATALOG_PREFIX = 'catalog:';

export function catalogSource(id: string): string {
  return `${CATALOG_PREFIX}${id}`;
}

export function documentedDataset(source: string): DocumentedDataset | undefined {
  if (!source.startsWith(CATALOG_PREFIX)) return undefined;
  const id = source.slice(CATALOG_PREFIX.length);
  return DOCUMENTED_DATASETS.find((dataset) => dataset.id === id);
}

export interface CompositionRow {
  name: string;
  size: number;
  /** Share of the summed component sizes, 0 to 1. */
  share: number;
  weight?: number;
  epochs?: number;
  documents?: number;
}

/** Components sorted by size, each with its share of the summed sizes. */
export function compositionRows(dataset: DocumentedDataset): CompositionRow[] {
  const sum = dataset.components.reduce((total, part) => total + part.size, 0) || 1;
  return [...dataset.components]
    .sort((a, b) => b.size - a.size)
    .map((part) => ({ ...part, share: part.size / sum }));
}

export function formatShare(value: number): string {
  if (value < 0.001) return '<0.1%';
  return `${(value * 100).toFixed(value < 0.1 ? 1 : 0)}%`;
}
