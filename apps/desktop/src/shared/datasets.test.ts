import { describe, expect, it } from 'vitest';
import { isScannedDataFile } from './datasets';

describe('isScannedDataFile', () => {
  it('accepts JSON Lines and Parquet, compressed or not', () => {
    expect(isScannedDataFile('train.jsonl')).toBe(true);
    expect(isScannedDataFile('shard-0001.json.gz')).toBe(true);
    expect(isScannedDataFile('data.PARQUET')).toBe(true);
  });

  it('leaves out files that configuration and notes also use', () => {
    expect(isScannedDataFile('config.json')).toBe(false);
    expect(isScannedDataFile('requirements.txt')).toBe(false);
    expect(isScannedDataFile('train.csv')).toBe(false);
  });

  it('leaves out the metrics files of training runs', () => {
    expect(isScannedDataFile('metrics.jsonl')).toBe(false);
    expect(isScannedDataFile('lr3e-4.metrics.jsonl')).toBe(false);
  });
});
