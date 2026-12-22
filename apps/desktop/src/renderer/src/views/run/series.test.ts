import { describe, expect, it } from 'vitest';
import {
  brokenStretches,
  downsample,
  extent,
  formatValue,
  nearestIndex,
  niceTicks,
  RunSeries,
  smooth,
  stepLabels,
  valueLabels,
} from './series';

describe('RunSeries', () => {
  it('splits rows into one series per metric against the step', () => {
    const series = new RunSeries();
    series.add([
      { step: 10, loss: 3 },
      { step: 20, loss: 2.5, eval_loss: 2.7 },
    ]);
    expect(series.xField).toBe('step');
    expect(series.metrics.get('loss')).toEqual({ x: [10, 20], y: [3, 2.5] });
    expect(series.metrics.get('eval_loss')).toEqual({ x: [20], y: [2.7] });
  });

  it('numbers records without a step field', () => {
    const series = new RunSeries();
    series.add([{ loss: 3 }, { loss: 2 }]);
    series.add([{ loss: 1 }]);
    expect(series.metrics.get('loss')?.x).toEqual([0, 1, 2]);
  });

  it('keeps values that are not finite, and skips such steps', () => {
    const series = new RunSeries();
    series.add([
      { step: 1, loss: Number.NaN },
      { step: Number.NaN, loss: 2 },
    ]);
    expect(series.metrics.get('loss')).toEqual({ x: [1], y: [Number.NaN] });
  });
});

describe('smooth', () => {
  it('starts at the first value instead of zero', () => {
    const out = smooth([4, 4, 4], 0.9);
    out.forEach((value) => expect(value).toBeCloseTo(4));
  });

  it('follows a step change gradually', () => {
    const out = smooth([0, 10, 10], 0.5);
    expect(out[0]).toBe(0);
    expect(out[1]).toBeCloseTo(10 * (0.5 / 0.75));
    expect(out[2]!).toBeGreaterThan(out[1]!);
  });

  it('goes on after a value that is not finite', () => {
    expect(smooth([4, Number.NaN, Infinity, 4], 0.5)).toEqual([4, Number.NaN, Infinity, 4]);
  });

  it('leaves values alone at weight 0', () => {
    const values = [1, 5, 2];
    expect(smooth(values, 0)).toBe(values);
  });
});

describe('downsample', () => {
  it('keeps the extremes of each bucket', () => {
    const x = Array.from({ length: 1000 }, (_, i) => i);
    const y = x.map((i) => (i === 517 ? 100 : 0));
    const reduced = downsample({ x, y }, 50);
    expect(reduced.x.length).toBeLessThanOrEqual(100);
    expect(Math.max(...reduced.y)).toBe(100);
    expect(reduced.x).toEqual([...reduced.x].sort((a, b) => a - b));
  });

  it('keeps the gaps, and the extremes beside them', () => {
    const x = Array.from({ length: 1000 }, (_, i) => i);
    const y = x.map((i) => (i >= 500 && i < 600 ? Number.NaN : i === 499 ? 9 : 1));
    const reduced = downsample({ x, y }, 50);
    expect(Math.max(...reduced.y.filter(Number.isFinite))).toBe(9);
    expect(reduced.x.filter((_, i) => Number.isNaN(reduced.y[i]!)).length).toBe(5);
    expect(reduced.x).toEqual([...reduced.x].sort((a, b) => a - b));
  });

  it('returns short series unchanged', () => {
    const series = { x: [1, 2], y: [3, 4] };
    expect(downsample(series, 10)).toBe(series);
  });
});

describe('brokenStretches', () => {
  it('finds where a series is not finite', () => {
    const y = [1, Number.NaN, Infinity, 2, Number.NaN];
    expect(brokenStretches({ x: [10, 20, 30, 40, 50], y })).toEqual([
      [20, 30],
      [50, 50],
    ]);
    expect(brokenStretches({ x: [1, 2], y: [3, 4] })).toEqual([]);
  });
});

describe('niceTicks', () => {
  it('uses round steps inside the range', () => {
    expect(niceTicks(0.13, 0.97, 5)).toEqual([0.2, 0.4, 0.6, 0.8]);
    expect(niceTicks(0, 12_000, 3)).toEqual([0, 5000, 10_000]);
    expect(niceTicks(2, 2)).toEqual([2]);
  });
});

describe('extent', () => {
  it('skips values that are not finite', () => {
    expect(extent([3, Number.NaN, -1, Infinity, 2])).toEqual([-1, 3]);
    expect(extent([Number.NaN])).toBeNull();
  });

  it('handles series too long to spread into arguments', () => {
    const values = Array.from({ length: 300_000 }, (_, i) => i);
    expect(extent(values)).toEqual([0, 299_999]);
  });
});

describe('nearestIndex', () => {
  it('finds the closest x', () => {
    expect(nearestIndex([0, 10, 20, 30], 14)).toBe(1);
    expect(nearestIndex([0, 10, 20, 30], 16)).toBe(2);
    expect(nearestIndex([0, 10], 99)).toBe(1);
    expect(nearestIndex([5], 0)).toBe(0);
  });
});

describe('formats', () => {
  it('writes values with four significant digits', () => {
    expect(formatValue(2.31415)).toBe('2.314');
    expect(formatValue(0.0003)).toBe('3.0e-4');
    expect(formatValue(12_800)).toBe('12,800');
  });

  it('shortens large steps', () => {
    expect(stepLabels([0, 500])).toEqual(['0', '500']);
    expect(stepLabels([20_000, 40_000])).toEqual(['20K', '40K']);
    expect(stepLabels([1_250_000, 1_500_000])).toEqual(['1.25M', '1.5M']);
  });

  it('tells the ticks of a narrow range apart', () => {
    expect(stepLabels([120_000, 120_200, 120_400])).toEqual(['120K', '120.2K', '120.4K']);
    expect(stepLabels([1_000_000, 1_000_500])).toEqual(['1,000,000', '1,000,500']);
    expect(valueLabels([12, 12.001, 12.002])).toEqual(['12', '12.001', '12.002']);
    expect(valueLabels([1.05e-4, 1.1e-4])).toEqual(['1.05e-4', '1.10e-4']);
    expect(valueLabels([0.2, 0.4])).toEqual(['0.2', '0.4']);
  });
});
