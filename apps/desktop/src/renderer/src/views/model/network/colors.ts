/**
 * Color scales for activations and weights. They draw on their own dark tiles, so the
 * same colors read in the light and dark themes: zero is the tile, positive values glow
 * cyan toward white, negative values glow orange.
 */

export type Rgb = readonly [number, number, number];

const ZERO: Rgb = [16, 20, 27];
const POSITIVE: Rgb = [111, 211, 255];
const POSITIVE_TOP: Rgb = [232, 248, 255];
const NEGATIVE: Rgb = [255, 138, 92];
const NEGATIVE_TOP: Rgb = [255, 226, 205];

function mix(a: Rgb, b: Rgb, t: number): Rgb {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/** t from -1 to 1. */
export function diverging(t: number): Rgb {
  const clamped = Math.max(-1, Math.min(1, t));
  const magnitude = Math.abs(clamped);
  const [base, top] = clamped >= 0 ? [POSITIVE, POSITIVE_TOP] : [NEGATIVE, NEGATIVE_TOP];
  return magnitude <= 0.75
    ? mix(ZERO, base, magnitude / 0.75)
    : mix(base, top, (magnitude - 0.75) / 0.25);
}

/** t from 0 to 1. */
export function sequential(t: number): Rgb {
  return diverging(Math.max(0, Math.min(1, t)));
}

export function cssColor([r, g, b]: Rgb): string {
  return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
}

/** The largest absolute value, for a scale shared by several maps. */
export function absMax(values: ArrayLike<number>): number {
  let max = 0;
  for (let i = 0; i < values.length; i += 1) {
    const value = Math.abs(values[i]!);
    if (value > max && Number.isFinite(value)) max = value;
  }
  return max;
}

export function range(values: ArrayLike<number>): [number, number] {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i]!;
    if (!Number.isFinite(value)) continue;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  return min <= max ? [min, max] : [0, 0];
}

/** Compact numbers for calculations: 0.0123, -1.53, 1,204. */
export function formatValue(value: number): string {
  if (!Number.isFinite(value)) return value > 0 ? '∞' : value < 0 ? '−∞' : '—';
  const magnitude = Math.abs(value);
  let text: string;
  if (magnitude === 0) text = '0';
  else if (magnitude >= 1000) text = Math.round(value).toLocaleString('en-US');
  else if (magnitude >= 10) text = value.toFixed(1);
  else if (magnitude >= 0.01) text = value.toFixed(3);
  else text = value.toExponential(1);
  return text.replace('-', '−');
}
