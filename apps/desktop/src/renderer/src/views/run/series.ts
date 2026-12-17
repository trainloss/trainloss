import type { RunRow } from '@shared/runs';

/** Fields used as the x axis, in order of preference. */
export const STEP_FIELDS = ['step', 'global_step', 'iteration', 'iter', 'trainer/global_step'];

export interface Series {
  x: number[];
  y: number[];
}

/** Metric series keyed by field name, in the order fields first appear. */
export class RunSeries {
  readonly metrics = new Map<string, Series>();
  xField: string | null = null;
  rows = 0;

  add(rows: RunRow[]): void {
    for (const row of rows) {
      this.xField ??= STEP_FIELDS.find((field) => field in row) ?? null;
      // Without a step field, records are numbered in order.
      const x = this.xField !== null ? row[this.xField] : this.rows;
      this.rows += 1;
      if (x === undefined) continue;
      for (const [field, value] of Object.entries(row)) {
        if (field === this.xField) continue;
        let series = this.metrics.get(field);
        if (!series) {
          series = { x: [], y: [] };
          this.metrics.set(field, series);
        }
        series.x.push(x);
        series.y.push(value);
      }
    }
  }
}

/**
 * Exponential moving average with the start-up bias removed, as TensorBoard smooths.
 * `weight` 0 leaves values unchanged.
 */
export function smooth(values: number[], weight: number): number[] {
  if (weight <= 0) return values;
  const out = new Array<number>(values.length);
  let last = 0;
  let count = 0;
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i]!;
    last = last * weight + (1 - weight) * value;
    count += 1;
    out[i] = last / (1 - weight ** count);
  }
  return out;
}

/**
 * Reduces a series to at most two points per bucket, its lowest and highest, so a line
 * drawn from it keeps every spike. Points stay in x order.
 */
export function downsample(series: Series, buckets: number): Series {
  const length = series.x.length;
  if (length <= buckets * 2) return series;
  const x: number[] = [];
  const y: number[] = [];
  const size = length / buckets;
  for (let b = 0; b < buckets; b += 1) {
    const start = Math.floor(b * size);
    const end = Math.min(length, Math.floor((b + 1) * size));
    let low = start;
    let high = start;
    for (let i = start; i < end; i += 1) {
      if (series.y[i]! < series.y[low]!) low = i;
      if (series.y[i]! > series.y[high]!) high = i;
    }
    for (const i of low <= high ? [low, high] : [high, low]) {
      if (x.length && x[x.length - 1] === series.x[i] && y[y.length - 1] === series.y[i]) continue;
      x.push(series.x[i]!);
      y.push(series.y[i]!);
    }
  }
  return { x, y };
}

/** The lowest and highest finite values, without spreading a long array into arguments. */
export function extent(values: number[]): [number, number] | null {
  let low = Infinity;
  let high = -Infinity;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    if (value < low) low = value;
    if (value > high) high = value;
  }
  return low <= high ? [low, high] : null;
}

/**
 * Round tick values inside [min, max], about `count` of them: steps of 1, 2 or 5 times a
 * power of ten, picked as d3 picks them.
 */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  if (min === max) return [min];
  const rough = (max - min) / Math.max(1, count);
  const power = 10 ** Math.floor(Math.log10(rough));
  const error = rough / power;
  const factor =
    error >= Math.sqrt(50) ? 10 : error >= Math.sqrt(10) ? 5 : error >= Math.SQRT2 ? 2 : 1;
  const step = factor * power;
  const ticks: number[] = [];
  for (let tick = Math.ceil(min / step) * step; tick <= max + step * 1e-9; tick += step) {
    // Repeated addition drifts; rounding to the step's precision removes it.
    ticks.push(Number(tick.toPrecision(12)));
  }
  return ticks;
}

/** The index of the point whose x is closest to `x`, in a series sorted by x. */
export function nearestIndex(xs: number[], x: number): number {
  let low = 0;
  let high = xs.length - 1;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (xs[middle]! < x) low = middle;
    else high = middle;
  }
  return Math.abs(xs[low]! - x) <= Math.abs(xs[high]! - x) ? low : high;
}

/** A metric value in at most four significant digits: 2.314, 3.0e-4, 12,800. */
export function formatValue(value: number): string {
  if (!Number.isFinite(value)) return String(value);
  const size = Math.abs(value);
  if (size !== 0 && (size < 1e-3 || size >= 1e6)) return value.toExponential(1);
  if (Number.isInteger(value)) return value.toLocaleString('en-US');
  return Number(value.toPrecision(4)).toLocaleString('en-US', { maximumFractionDigits: 6 });
}

/** A compact axis label: 1.2K, 40K, 1.5M. */
export function formatStep(value: number): string {
  const size = Math.abs(value);
  if (size >= 1e6) return `${Number((value / 1e6).toPrecision(3))}M`;
  if (size >= 1e4) return `${Number((value / 1e3).toPrecision(3))}K`;
  return Number(value.toPrecision(4)).toLocaleString('en-US');
}
