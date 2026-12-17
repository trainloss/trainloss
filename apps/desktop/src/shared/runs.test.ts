import { describe, expect, it } from 'vitest';
import { runFileFormat, runName } from './runs';

describe('runFileFormat', () => {
  it('recognizes metrics files by name', () => {
    expect(runFileFormat('metrics.jsonl')).toBe('jsonl');
    expect(runFileFormat('eval.metrics.jsonl')).toBe('jsonl');
    expect(runFileFormat('metrics.csv')).toBe('csv');
    expect(runFileFormat('train.jsonl')).toBeNull();
  });
});

describe('runName', () => {
  it('names a run after its folder', () => {
    expect(runName({ path: '/w/runs/lr-3e-4/metrics.jsonl', format: 'jsonl' })).toBe('lr-3e-4');
    expect(runName({ path: 'C:\\w\\out\\smol', format: 'trainer' })).toBe('smol');
  });
});
