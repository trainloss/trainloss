import { describe, expect, it } from 'vitest';
import { PLANE_SIZE } from './layout';
import { embeddingCell, visibleText } from './tokens';

describe('embeddingCell', () => {
  it('places IDs row by row inside the plane', () => {
    const first = embeddingCell(0, 100);
    const last = embeddingCell(99, 100);
    expect(first.x).toBe(0);
    expect(Math.abs(first.y)).toBeLessThan(PLANE_SIZE / 2);
    expect(last.z).toBeGreaterThan(first.z);
    expect(last.y).toBeLessThan(first.y);
    expect(embeddingCell(1, 100).y).toBe(first.y);
  });
});

describe('visibleText', () => {
  it('marks spaces, newlines and empty pieces', () => {
    expect(visibleText(' the')).toBe('·the');
    expect(visibleText('a\nb')).toBe('a⏎b');
    expect(visibleText('')).toBe('∅');
  });
});
