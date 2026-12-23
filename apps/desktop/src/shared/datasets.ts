import { runFileFormat } from './runs';

/**
 * Files the workspace scan treats as datasets. Plain JSON and text files are left out:
 * configuration and notes use them too. They can still be opened from the Datasets view.
 * A training run's metrics file is left out too; the Runs view lists it.
 */
export function isScannedDataFile(name: string): boolean {
  return /\.(jsonl|jsonl\.gz|json\.gz|parquet)$/i.test(name) && !runFileFormat(name);
}

/** Files the engine reads as data. */
export function isDataFile(name: string): boolean {
  return /\.(jsonl|jsonl\.gz|json|json\.gz|parquet|txt)$/i.test(name) && !runFileFormat(name);
}
