import { describe, expect, it } from 'vitest';
import { ago, authorList, compact, dayOf, relatedLabel } from './words';

describe('words for numbers and dates', () => {
  it('writes counts for a tight place', () => {
    expect([950, 1_234, 12_340_000].map(compact)).toEqual(['950', '1.2K', '12.3M']);
  });

  it('says how long ago something was', () => {
    const now = Date.parse('2026-12-23T12:00:00Z');
    expect(ago('2026-12-23T11:59:30Z', now)).toBe('just now');
    expect(ago('2026-12-23T09:00:00Z', now)).toBe('3 hours ago');
    expect(ago('2026-12-22T09:00:00Z', now)).toBe('yesterday');
    expect(ago('2024-12-01T00:00:00Z', now)).toBe('2 years ago');
    expect(ago(null, now)).toBeNull();
    expect(dayOf('not a date')).toBeNull();
  });

  it('shortens a long list of authors', () => {
    expect(authorList(['Ada', 'Bo'])).toBe('Ada, Bo');
    expect(authorList(['Ada', 'Bo', 'Cy', 'Di', 'Eve'])).toBe('Ada, Bo, Cy and 2 more');
  });

  it('names what results are connected to', () => {
    expect(relatedLabel('arxiv:2305.07759')).toBe('Cites arXiv 2305.07759');
    expect(relatedLabel('base_model:owner/tiny')).toBe('Made from tiny');
    expect(relatedLabel('dataset:roneneldan/TinyStories')).toBe('Trained on TinyStories');
  });
});
