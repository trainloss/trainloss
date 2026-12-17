/**
 * Files the workspace scan treats as datasets. Plain JSON and text files are left out:
 * configuration and notes use them too. They can still be opened from the Datasets view.
 */
export function isScannedDataFile(name: string): boolean {
  return /\.(jsonl|jsonl\.gz|json\.gz|parquet)$/i.test(name);
}
