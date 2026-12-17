/** The numeric fields of one logged record, such as `{ step: 100, loss: 2.31 }`. */
export type RunRow = Record<string, number>;

/**
 * - `jsonl`: one JSON object per line, as TrainLoss's logger writes `metrics.jsonl`.
 * - `csv`: a header line and one row per record, as Lightning's CSVLogger writes.
 * - `trainer`: a Hugging Face Trainer output folder, read from its latest checkpoint's
 *   `trainer_state.json`.
 */
export type RunFormat = 'jsonl' | 'csv' | 'trainer';

export interface RunEntry {
  /** A metrics file, or for `trainer`, the output folder. */
  path: string;
  format: RunFormat;
}

export interface RunChunk {
  rows: RunRow[];
  /** Where the next read starts. */
  offset: number;
  /** True when `rows` replace everything read before, as for a rewritten file. */
  reset: boolean;
  /** True when more is already written and another read should follow. */
  more: boolean;
}

/** The format of a metrics file, from its name. */
export function runFileFormat(name: string): RunFormat | null {
  const lower = name.toLowerCase();
  if (lower === 'metrics.jsonl' || lower.endsWith('.metrics.jsonl')) return 'jsonl';
  if (lower === 'metrics.csv') return 'csv';
  return null;
}

/** A run's name: its folder's name, since metrics files share one file name. */
export function runName(entry: RunEntry): string {
  const parts = entry.path.split(/[\\/]/).filter(Boolean);
  const name = entry.format === 'trainer' ? parts[parts.length - 1] : parts[parts.length - 2];
  return name ?? entry.path;
}
