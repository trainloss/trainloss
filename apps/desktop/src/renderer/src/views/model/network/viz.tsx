import { useEffect, useRef, type MouseEvent } from 'react';
import { absMax, cssColor, diverging, formatValue, type Rgb } from './colors';
import styles from './Network.module.css';
import { tip } from '../../../ui/Tooltip';

/** Pixels of a 2-D array drawn into a canvas, one canvas pixel per value. */
function paint(
  canvas: HTMLCanvasElement,
  width: number,
  height: number,
  color: (index: number) => Rgb,
): void {
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  if (!context) return;
  const image = context.createImageData(width, height);
  for (let i = 0; i < width * height; i += 1) {
    const [r, g, b] = color(i);
    image.data[i * 4] = r;
    image.data[i * 4 + 1] = g;
    image.data[i * 4 + 2] = b;
    image.data[i * 4 + 3] = 255;
  }
  context.putImageData(image, 0, 0);
}

export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface MapProps {
  values: Float32Array;
  width: number;
  height: number;
  /** Values at ±scale reach the brightest colors. */
  scale: number;
  /** Display width in CSS pixels; height follows the aspect ratio. */
  size: number;
  highlight?: Box | null;
  /** A second box, such as the unit a window produces. */
  mark?: { x: number; y: number } | null;
  dimmed?: boolean;
  label?: string;
  onPick?(x: number, y: number, event: MouseEvent): void;
}

/** One feature map, weight kernel or image channel as a heat map. */
export function MapCanvas({
  values,
  width,
  height,
  scale,
  size,
  highlight,
  mark,
  dimmed,
  label,
  onPick,
}: MapProps) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!canvas.current) return;
    const inverse = scale > 0 ? 1 / scale : 0;
    paint(canvas.current, width, height, (i) => diverging(values[i]! * inverse));
  }, [values, width, height, scale]);
  const pixel = size / width;
  return (
    <div className={styles.map} data-dimmed={dimmed || undefined} {...tip(label)}>
      <canvas
        ref={canvas}
        className={styles.pixels}
        style={{
          width: size,
          height: (size * height) / width,
          cursor: onPick ? 'crosshair' : undefined,
        }}
        onClick={(event) => {
          if (!onPick) return;
          const rect = event.currentTarget.getBoundingClientRect();
          const x = Math.floor(((event.clientX - rect.left) / rect.width) * width);
          const y = Math.floor(((event.clientY - rect.top) / rect.height) * height);
          onPick(Math.min(width - 1, Math.max(0, x)), Math.min(height - 1, Math.max(0, y)), event);
        }}
      />
      {highlight ? (
        <span
          className={styles.window}
          style={{
            left: highlight.x * pixel,
            top: highlight.y * pixel,
            width: highlight.width * pixel,
            height: highlight.height * pixel,
          }}
        />
      ) : null}
      {mark ? (
        <span
          className={styles.unit}
          style={{ left: mark.x * pixel, top: mark.y * pixel, width: pixel, height: pixel }}
        />
      ) : null}
    </div>
  );
}

interface VectorProps {
  values: Float32Array;
  scale?: number;
  labels?: readonly string[] | null;
  selected?: number | null;
  silenced?: readonly number[];
  onPick?(index: number, event: MouseEvent): void;
  /** Bars up to this many values; a wrapped heat strip beyond. */
  barLimit?: number;
  /** The widest the heat strip may be drawn, in pixels. */
  maxWidth?: number;
}

/** A vector of units: bars when short, a wrapped heat strip when long. */
export function VectorView({
  values,
  scale,
  labels,
  selected,
  silenced = [],
  onPick,
  barLimit = 96,
  maxWidth = 420,
}: VectorProps) {
  const shared = scale ?? (absMax(values) || 1);
  const off = new Set(silenced);
  if (values.length <= barLimit) {
    return (
      <div className={styles.bars} role="list">
        {Array.from(values, (value, index) => (
          <button
            key={index}
            type="button"
            role="listitem"
            className={styles.barUnit}
            data-selected={selected === index || undefined}
            data-dimmed={off.has(index) || undefined}
            {...tip(`${labels?.[index] ?? `Unit ${index + 1}`}: ${formatValue(value)}`)}
            onClick={(event) => onPick?.(index, event)}
          >
            <span className={styles.barTrack}>
              <span
                className={styles.barFill}
                data-negative={value < 0 || undefined}
                style={{ height: `${Math.min(100, (Math.abs(value) / shared) * 100)}%` }}
              />
            </span>
            {labels && values.length <= 32 ? (
              <span className={styles.barName}>{labels[index]}</span>
            ) : null}
          </button>
        ))}
      </div>
    );
  }
  const columns = Math.min(64, Math.ceil(Math.sqrt(values.length * 4)));
  const rows = Math.ceil(values.length / columns);
  const padded = new Float32Array(columns * rows);
  padded.set(values);
  return (
    <MapCanvas
      values={padded}
      width={columns}
      height={rows}
      scale={shared}
      size={Math.min(maxWidth, columns * 7)}
      onPick={
        onPick
          ? (x, y, event) => onPick(Math.min(values.length - 1, y * columns + x), event)
          : undefined
      }
    />
  );
}

/** A color key for the heat maps. */
export function ScaleKey({
  scale,
  label,
  positive = false,
}: {
  scale: number;
  label?: string;
  /** Values that are never negative, such as attention shares: the key runs from 0. */
  positive?: boolean;
}) {
  const stops = positive
    ? [0, 0.25, 0.5, 0.75, 1].map((t) => `${cssColor(diverging(t))} ${t * 100}%`)
    : [-1, -0.5, 0, 0.5, 1].map((t) => `${cssColor(diverging(t))} ${(t + 1) * 50}%`);
  return (
    <div className={styles.scaleKey}>
      {label ? <span>{label}</span> : null}
      <span>{positive ? '0' : formatValue(-scale)}</span>
      <span
        className={styles.scaleRamp}
        style={{ background: `linear-gradient(to right, ${stops.join(', ')})` }}
      />
      <span>{formatValue(scale)}</span>
    </div>
  );
}
