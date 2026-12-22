import { useLayoutEffect, useMemo, useRef, useState, type PointerEvent } from 'react';
import { tip } from '../../ui/Tooltip';
import styles from './RunEditor.module.css';
import {
  brokenStretches,
  downsample,
  extent,
  formatValue,
  nearestIndex,
  niceTicks,
  smooth,
  stepLabels,
  valueLabels,
  type Series,
} from './series';

const HEIGHT = 180;
/** `left` is the least; long labels get more. */
const MARGIN = { top: 8, right: 12, bottom: 22, left: 52 };
/** The width of a character of an axis label, in pixels. */
const LABEL_CHARACTER = 6;
/** Pixels from the right edge within which a step label is set to end at the edge. */
const END_ROOM = 24;

/** A line through the values that are finite. It stops where they are not. */
function linePath(series: Series, toX: (x: number) => number, toY: (y: number) => number): string {
  let path = '';
  let drawing = false;
  for (let i = 0; i < series.x.length; i += 1) {
    const y = series.y[i]!;
    const finite = Number.isFinite(y);
    if (finite) {
      const point = `${toX(series.x[i]!).toFixed(1)},${toY(y).toFixed(1)}`;
      // A line of no length draws a value between two gaps as a dot.
      path += drawing ? `L${point}` : `M${point}h0`;
    }
    drawing = finite;
  }
  return path;
}

/** Marks along the bottom of a chart over the steps where a series is NaN or infinite. */
function brokenPath(series: Series, toX: (x: number) => number): string {
  let path = '';
  let end = -Infinity;
  for (const [from, to] of brokenStretches(series)) {
    // Stretches closer than a pixel are one mark.
    path += toX(from) - end < 1 ? '' : `M${toX(from).toFixed(1)},${HEIGHT - MARGIN.bottom}`;
    end = toX(to);
    path += `H${end.toFixed(1)}`;
  }
  return path;
}

/**
 * One metric against the step: the raw values faintly and, with smoothing, the smoothed
 * line on top. Steps where the value is NaN or infinite are marked along the bottom.
 * Hovering shows the nearest record.
 */
export function LineChart({
  name,
  series,
  version,
  smoothing,
  xLabel,
}: {
  name: string;
  series: Series;
  /** Changes when points are added, since the series grows in place. */
  version: number;
  smoothing: number;
  xLabel: string;
}) {
  const host = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [hover, setHover] = useState<number | null>(null);

  useLayoutEffect(() => {
    const element = host.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.floor(entry.contentRect.width));
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const plot = useMemo(() => {
    const innerHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
    const range = extent(series.y);
    // A run that was resumed can go back to an earlier step.
    const steps = extent(series.x);
    if (!range || !steps || !width) return null;
    const [xMin, xMax] = steps;
    let [yMin, yMax] = range;
    if (yMin === yMax) {
      yMin -= Math.abs(yMin) * 0.1 || 1;
      yMax += Math.abs(yMax) * 0.1 || 1;
    }
    const pad = (yMax - yMin) * 0.05;
    yMin -= pad;
    yMax += pad;
    const yTicks = niceTicks(yMin, yMax, 4);
    const yLabels = valueLabels(yTicks);
    const longest = Math.max(0, ...yLabels.map((label) => label.length));
    const left = Math.max(MARGIN.left, longest * LABEL_CHARACTER + 10);
    const innerWidth = Math.max(10, width - left - MARGIN.right);
    const xTicks = niceTicks(xMin, xMax, Math.max(2, Math.floor(innerWidth / 90)));
    const toX = (x: number) =>
      left + (xMax === xMin ? innerWidth / 2 : ((x - xMin) / (xMax - xMin)) * innerWidth);
    const toY = (y: number) => MARGIN.top + (1 - (y - yMin) / (yMax - yMin)) * innerHeight;
    const smoothed = smoothing > 0 ? smooth(series.y, smoothing) : null;
    return {
      left,
      innerWidth,
      toX,
      toY,
      xMin,
      xMax,
      smoothed,
      raw: linePath(downsample(series, innerWidth), toX, toY),
      line: smoothed
        ? linePath(downsample({ x: series.x, y: smoothed }, innerWidth), toX, toY)
        : null,
      broken: brokenPath(series, toX),
      yTicks,
      yLabels,
      xTicks,
      xLabels: stepLabels(xTicks),
    };
    // The series grows in place; `version` marks each change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [series, version, smoothing, width]);

  const onMove = (event: PointerEvent<SVGRectElement>) => {
    if (!plot) return;
    const box = event.currentTarget.getBoundingClientRect();
    const ratio = (event.clientX - box.left) / box.width;
    const x = plot.xMin + ratio * (plot.xMax - plot.xMin);
    setHover(nearestIndex(series.x, x));
  };

  const latest = series.y[series.y.length - 1];
  const shown = hover !== null && hover < series.x.length ? hover : null;
  const shownY = shown === null ? Number.NaN : (plot?.smoothed ?? series.y)[shown]!;
  const single = series.x.length === 1;

  return (
    <figure className={styles.chart}>
      <figcaption className={styles.chartHeader}>
        <span className={styles.chartName}>{name}</span>
        {latest !== undefined ? (
          <span
            className={styles.latest}
            data-broken={!Number.isFinite(latest) || undefined}
            {...tip('Latest value')}
          >
            {formatValue(latest)}
          </span>
        ) : null}
      </figcaption>
      <div ref={host} className={styles.plot}>
        {plot ? (
          <svg width={width} height={HEIGHT} role="img" aria-label={`${name} by ${xLabel}`}>
            {plot.yTicks.map((tick, index) => (
              <g key={`y${tick}`}>
                <line
                  className={styles.gridLine}
                  x1={plot.left}
                  x2={plot.left + plot.innerWidth}
                  y1={plot.toY(tick)}
                  y2={plot.toY(tick)}
                />
                <text
                  className={styles.tick}
                  x={plot.left - 6}
                  y={plot.toY(tick)}
                  textAnchor="end"
                  dominantBaseline="middle"
                >
                  {plot.yLabels[index]}
                </text>
              </g>
            ))}
            {plot.xTicks.map((tick, index) => {
              const x = plot.toX(tick);
              // A label at the right end would run off the chart, so it ends at the edge.
              const atEdge = width - x < END_ROOM;
              return (
                <text
                  key={`x${tick}`}
                  className={styles.tick}
                  x={atEdge ? width - 1 : x}
                  y={HEIGHT - 6}
                  textAnchor={atEdge ? 'end' : 'middle'}
                >
                  {plot.xLabels[index]}
                </text>
              );
            })}
            {single ? (
              <circle
                className={styles.point}
                cx={plot.toX(series.x[0]!)}
                cy={plot.toY(series.y[0]!)}
                r={4}
              />
            ) : (
              <>
                <path className={plot.line ? styles.raw : styles.line} d={plot.raw} />
                {plot.line ? <path className={styles.line} d={plot.line} /> : null}
              </>
            )}
            {plot.broken ? <path className={styles.broken} d={plot.broken} /> : null}
            {shown !== null ? (
              <g>
                <line
                  className={styles.crosshair}
                  x1={plot.toX(series.x[shown]!)}
                  x2={plot.toX(series.x[shown]!)}
                  y1={MARGIN.top}
                  y2={HEIGHT - MARGIN.bottom}
                />
                {Number.isFinite(shownY) ? (
                  <circle
                    className={styles.point}
                    cx={plot.toX(series.x[shown]!)}
                    cy={plot.toY(shownY)}
                    r={4}
                  />
                ) : null}
              </g>
            ) : null}
            <rect
              className={styles.hit}
              x={plot.left}
              y={MARGIN.top}
              width={plot.innerWidth}
              height={HEIGHT - MARGIN.top - MARGIN.bottom}
              onPointerMove={onMove}
              onPointerLeave={() => setHover(null)}
            />
          </svg>
        ) : width && series.y.length ? (
          <p className={styles.noPlot}>Every value is NaN or infinite</p>
        ) : null}
        {plot && shown !== null ? (
          <div
            className={styles.tooltip}
            style={{
              left: Math.min(plot.toX(series.x[shown]!) + 10, width - 150),
              top: MARGIN.top,
            }}
          >
            <div>
              <span>{xLabel}</span>
              <span>{series.x[shown]!.toLocaleString('en-US')}</span>
            </div>
            <div>
              <span>Value</span>
              <span>{formatValue(series.y[shown]!)}</span>
            </div>
            {plot.smoothed && Number.isFinite(shownY) ? (
              <div>
                <span>Smoothed</span>
                <span>{formatValue(shownY)}</span>
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </figure>
  );
}
