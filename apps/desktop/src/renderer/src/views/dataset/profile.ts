import { ROWS_PER_PAGE, type TablePage } from '@shared/hub';
import { callEngine } from '../../state/engine';

export interface DatasetFields {
  text: string | null;
  groups: { name: string; distinct: number }[];
}

export interface Totals {
  documents: number;
  characters: number;
  bytes: number;
  tokens: number | null;
}

export interface DatasetProfile extends Totals {
  files: { path: string; documents: number; size: number }[];
  fileCount: number;
  textField: string;
  groupField: string | null;
  complete: boolean;
  limit: number;
  groups: (Totals & { name: string })[];
  lengths: { edges: number[]; counts: number[] };
}

export type ProfileMeasure = 'documents' | 'characters' | 'tokens';

export const PROFILE_MEASURES: { id: ProfileMeasure; label: string }[] = [
  { id: 'documents', label: 'Documents' },
  { id: 'characters', label: 'Characters' },
  { id: 'tokens', label: 'Tokens' },
];

export function loadFields(path: string): Promise<DatasetFields> {
  return callEngine<DatasetFields>('dataset.fields', { path });
}

export function runProfile(
  path: string,
  groupField: string | null,
  tokenizer: Record<string, string> | null,
): Promise<DatasetProfile> {
  return callEngine<DatasetProfile>('dataset.profile', { path, groupField, tokenizer });
}

/** One page of the rows in one of a dataset's files. */
export interface FileRows extends TablePage {
  /** Every data file of the dataset, by its path below the dataset's folder. */
  files: string[];
  file: string;
}

export function loadRows(
  path: string,
  file: string | null,
  offset: number,
  query: string,
): Promise<FileRows> {
  return callEngine<FileRows>('dataset.rows', { path, file, offset, limit: ROWS_PER_PAGE, query });
}

export interface MeasuredRow {
  name: string;
  value: number;
  share: number;
}

/** Groups sorted by one measure, each with its share of the total. */
export function measuredRows(profile: DatasetProfile, measure: ProfileMeasure): MeasuredRow[] {
  const value = (totals: Totals) => totals[measure] ?? 0;
  const total = profile.groups.reduce((sum, group) => sum + value(group), 0) || 1;
  return profile.groups
    .map((group) => ({ name: group.name, value: value(group), share: value(group) / total }))
    .sort((a, b) => b.value - a.value);
}

/** Compact powers of two for length bins: 1, 512, 2K, 1M. */
export function binLabel(edge: number): string {
  if (edge >= 1 << 20) return `${edge / (1 << 20)}M`;
  if (edge >= 1 << 10) return `${edge / (1 << 10)}K`;
  return String(edge);
}
