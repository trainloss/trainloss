/** How long a part an edit added takes to grow into place, in seconds. */
export const GROW_SECONDS = 0.75;
/** Delay between successive added layers, so a run of new layers comes in one by one. */
export const GROW_STAGGER = 0.06;
/** The longest stagger, so many added layers still arrive quickly. */
const MAX_DELAY = 1.2;

/** The delay for the n-th added layer, counted from 0. */
export function growDelay(order: number): number {
  return Math.min(MAX_DELAY, Math.max(0, order) * GROW_STAGGER);
}

/**
 * How far a growing part is, from 0 to 1, after `elapsed` seconds when it starts after
 * `delay`. It eases out with a slight overshoot, so parts settle into place.
 */
export function growth(elapsed: number, delay: number): number {
  const t = Math.min(1, Math.max(0, (elapsed - delay) / GROW_SECONDS));
  if (t >= 1) return 1;
  const c1 = 1.4;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}

/** Whether every part has finished growing. */
export function grown(elapsed: number, lastDelay: number): boolean {
  return elapsed >= lastDelay + GROW_SECONDS;
}

/** How long a part an edit removed takes to shrink away, in seconds. */
export const SHRINK_SECONDS = 0.55;

/**
 * How much of a removed part is left, from 1 to 0, after `elapsed` seconds when it starts
 * after `delay`. It swells slightly first, so the eye catches it, then shrinks away.
 */
export function shrinkage(elapsed: number, delay: number): number {
  const t = Math.min(1, Math.max(0, (elapsed - delay) / SHRINK_SECONDS));
  if (t >= 1) return 0;
  const c1 = 1.7;
  const c3 = c1 + 1;
  return Math.max(0, 1 - (c3 * t * t * t - c1 * t * t));
}

/** Whether every removed part has shrunk away. */
export function shrunk(elapsed: number, lastDelay: number): boolean {
  return elapsed >= lastDelay + SHRINK_SECONDS;
}
