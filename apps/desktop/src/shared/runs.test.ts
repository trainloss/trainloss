import { describe, expect, it } from 'vitest';
import { isRunPath, runFileFormat, runName } from './runs';

describe('runFileFormat', () => {
  it('recognizes metrics files by name', () => {
    expect(runFileFormat('metrics.jsonl')).toBe('jsonl');
    expect(runFileFormat('eval.metrics.jsonl')).toBe('jsonl');
    expect(runFileFormat('metrics.csv')).toBe('csv');
    expect(runFileFormat('train.jsonl')).toBeNull();
  });
});

describe('isRunPath', () => {
  it('knows the files and folders a run is found by', () => {
    for (const path of [
      '/w/runs/a/metrics.jsonl',
      'C:\\w\\out\\checkpoint-20',
      '/w/out/trainer_state.json',
    ]) {
      expect(isRunPath(path)).toBe(true);
    }
    expect(isRunPath('/w/runs/a')).toBe(false);
    expect(isRunPath('/w/data/metrics.json')).toBe(false);
  });
});

describe('runName', () => {
  it('names a run after its folder', () => {
    expect(runName('/w/runs/lr-3e-4/metrics.jsonl')).toBe('lr-3e-4');
    expect(runName('C:\\w\\out\\smol')).toBe('smol');
  });
});
