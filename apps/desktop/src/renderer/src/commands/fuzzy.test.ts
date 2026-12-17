import { describe, expect, it } from 'vitest';
import { fuzzyMatch } from './fuzzy';

describe('fuzzyMatch', () => {
  it('matches every candidate for an empty query', () => {
    expect(fuzzyMatch('', 'Toggle Panel')).toEqual({ score: 0, positions: [] });
  });

  it('returns null when characters are missing', () => {
    expect(fuzzyMatch('xyz', 'Toggle Panel')).toBeNull();
  });

  it('records matched positions', () => {
    expect(fuzzyMatch('tp', 'Toggle Panel')?.positions).toEqual([0, 7]);
  });

  it('ranks consecutive matches above scattered ones', () => {
    const consecutive = fuzzyMatch('pan', 'Toggle Panel')!;
    const scattered = fuzzyMatch('pan', 'Open a New Window')!;
    expect(consecutive.score).toBeGreaterThan(scattered.score);
  });

  it('ignores case', () => {
    expect(fuzzyMatch('SETT', 'Open Settings')).not.toBeNull();
  });
});
