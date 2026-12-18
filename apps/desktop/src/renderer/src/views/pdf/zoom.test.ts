import { describe, expect, it } from 'vitest';
import { fitPercent, nextZoom, ZOOM_STOPS } from './zoom';

const LETTER = { width: 612, height: 792 };

describe('nextZoom', () => {
  it('steps to the next stop either way', () => {
    expect(nextZoom(100, 1)).toBe(110);
    expect(nextZoom(100, -1)).toBe(90);
    expect(nextZoom(133, 1)).toBe(150);
    expect(nextZoom(133, -1)).toBe(125);
  });

  it('stays inside the stops', () => {
    expect(nextZoom(ZOOM_STOPS.at(-1)!, 1)).toBe(ZOOM_STOPS.at(-1));
    expect(nextZoom(ZOOM_STOPS[0]!, -1)).toBe(ZOOM_STOPS[0]);
  });
});

describe('fitPercent', () => {
  it('fits the width, leaving room at each side', () => {
    // 612 points are 816 pixels at 100%; 864 - 48 = 816 pixels free.
    expect(fitPercent(LETTER, { width: 864, height: 400 }, 'fit-width', 0)).toBe(100);
  });

  it('fits the whole page by its taller side', () => {
    // 792 points are 1056 pixels; 576 - 48 = 528 pixels free, half of that.
    expect(fitPercent(LETTER, { width: 2000, height: 576 }, 'fit-page', 0)).toBe(50);
  });

  it('swaps the sides of a turned page', () => {
    expect(fitPercent(LETTER, { width: 1104, height: 4000 }, 'fit-width', 90)).toBe(100);
  });
});
