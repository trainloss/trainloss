import { describe, expect, it } from 'vitest';
import { GROW_SECONDS, growDelay, grown, growth } from './grow';

describe('growth', () => {
  it('starts at zero, waits for its delay and ends at one', () => {
    expect(growth(0, 0)).toBeCloseTo(0);
    expect(growth(0.2, 0.3)).toBe(0);
    expect(growth(GROW_SECONDS, 0)).toBe(1);
    expect(growth(10, 0)).toBe(1);
  });

  it('overshoots a little before it settles', () => {
    const samples = Array.from({ length: 20 }, (_, i) => growth((i / 20) * GROW_SECONDS, 0));
    expect(Math.max(...samples)).toBeGreaterThan(1);
    expect(Math.max(...samples)).toBeLessThan(1.15);
  });
});

describe('growDelay', () => {
  it('staggers added layers and caps the wait', () => {
    expect(growDelay(0)).toBe(0);
    expect(growDelay(2)).toBeGreaterThan(growDelay(1));
    expect(growDelay(1000)).toBeLessThanOrEqual(1.2);
    expect(grown(growDelay(3) + GROW_SECONDS, growDelay(3))).toBe(true);
  });
});
