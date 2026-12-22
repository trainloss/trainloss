/** Fields used as the step, in order of preference. */
export const STEP_FIELDS = ['step', 'global_step', 'iteration', 'iter', 'trainer/global_step'];

/** The file a Hugging Face Trainer logs to, in its output folder and in each checkpoint. */
export const TRAINER_STATE = 'trainer_state.json';
/** A Trainer checkpoint's folder, by the step it was saved at. */
export const CHECKPOINT_FOLDER = /^checkpoint-(\d+)$/;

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

/** Whether a file or folder of this path makes its folder a run, or is a run itself. */
export function isRunPath(path: string): boolean {
  const name = path.split(/[\\/]/).pop() ?? '';
  return runFileFormat(name) !== null || name === TRAINER_STATE || CHECKPOINT_FOLDER.test(name);
}

/** A run's name: its folder's name, since metrics files share one file name. */
export function runName(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean);
  const last = parts[parts.length - 1] ?? path;
  return runFileFormat(last) ? (parts[parts.length - 2] ?? last) : last;
}
