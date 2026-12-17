import { describe, expect, it } from 'vitest';
import { binLabel, measuredRows, type DatasetProfile } from './profile';

const profile: DatasetProfile = {
  files: [],
  fileCount: 1,
  textField: 'text',
  groupField: 'source',
  complete: true,
  limit: 100_000,
  documents: 4,
  characters: 100,
  bytes: 100,
  tokens: null,
  groups: [
    { name: 'web', documents: 3, characters: 20, bytes: 20, tokens: null },
    { name: 'books', documents: 1, characters: 80, bytes: 80, tokens: null },
  ],
  lengths: { edges: [0, 1, 2], counts: [0, 0, 4] },
};

describe('measuredRows', () => {
  it('ranks groups by the chosen measure', () => {
    expect(measuredRows(profile, 'documents').map((row) => row.name)).toEqual(['web', 'books']);
    const byCharacters = measuredRows(profile, 'characters');
    expect(byCharacters.map((row) => [row.name, row.share])).toEqual([
      ['books', 0.8],
      ['web', 0.2],
    ]);
  });

  it('treats missing token counts as zero', () => {
    expect(measuredRows(profile, 'tokens').every((row) => row.value === 0)).toBe(true);
  });
});

describe('binLabel', () => {
  it('shortens powers of two', () => {
    expect(binLabel(512)).toBe('512');
    expect(binLabel(2048)).toBe('2K');
    expect(binLabel(1 << 24)).toBe('16M');
  });
});
