import { IMAGENET_MEAN, IMAGENET_STD, type Tensor } from '@trainloss/models';
import { useEffect, useRef, type MouseEvent } from 'react';
import { absMax, cssColor, diverging, formatValue, type Rgb } from './colors';
import styles from './Network.module.css';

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
    <div className={styles.map} data-dimmed={dimmed || undefined} title={label}>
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

/** A normalized RGB input shown in its original colors. */
export function ImageCanvas({
  tensor,
  size,
  highlight,
  onPick,
}: {
  tensor: Tensor;
  size: number;
  highlight?: Box | null;
  onPick?(x: number, y: number): void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [, height, width] = tensor.shape as [number, number, number];
  useEffect(() => {
    if (!canvas.current) return;
    const plane = width * height;
    paint(canvas.current, width, height, (i) => {
      const channel = (c: number) =>
        Math.max(
          0,
          Math.min(255, (tensor.data[c * plane + i]! * IMAGENET_STD[c]! + IMAGENET_MEAN[c]!) * 255),
        );
      return [channel(0), channel(1), channel(2)];
    });
  }, [tensor, width, height]);
  const pixel = size / width;
  return (
    <div className={styles.map}>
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
          onPick(Math.min(width - 1, Math.max(0, x)), Math.min(height - 1, Math.max(0, y)));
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
    </div>
  );
}

interface GridProps {
  tensor: Tensor;
  /** Maps shown before the rest are summarized. */
  limit: number;
  size: number;
  scale?: number;
  selected?: number | null;
  silenced?: readonly number[];
  onPick?(channel: number, x: number, y: number, event: MouseEvent): void;
  highlight?: { channels: ReadonlySet<number>; box: Box } | null;
  mark?: { channel: number; x: number; y: number } | null;
  labelOf?(channel: number): string;
}

/** Feature maps side by side, sharing one color scale. */
export function MapGrid({
  tensor,
  limit,
  size,
  scale,
  selected,
  silenced = [],
  onPick,
  highlight,
  mark,
  labelOf,
}: GridProps) {
  const [channels, height, width] = tensor.shape as [number, number, number];
  const plane = height * width;
  const shared = scale ?? absMax(tensor.data);
  const shown = Math.min(channels, limit);
  const off = new Set(silenced);
  return (
    <div className={styles.grid}>
      {Array.from({ length: shown }, (_, channel) => (
        <figure
          key={channel}
          className={styles.cell}
          data-selected={selected === channel || undefined}
        >
          <MapCanvas
            values={tensor.data.subarray(channel * plane, (channel + 1) * plane)}
            width={width}
            height={height}
            scale={shared}
            size={size}
            dimmed={off.has(channel)}
            highlight={highlight?.channels.has(channel) ? highlight.box : null}
            mark={mark?.channel === channel ? mark : null}
            label={labelOf ? labelOf(channel) : `Map ${channel + 1}`}
            onPick={onPick ? (x, y, event) => onPick(channel, x, y, event) : undefined}
          />
          <figcaption>{labelOf ? labelOf(channel) : channel + 1}</figcaption>
        </figure>
      ))}
      {channels > shown ? <p className={styles.more}>and {channels - shown} more maps</p> : null}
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
            title={`${labels?.[index] ?? `Unit ${index + 1}`}: ${formatValue(value)}`}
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

/** Positions of a sequence by their values, one row per token. */
export function SequenceHeat({
  tensor,
  tokens,
  columns = 192,
  selected,
  onPick,
}: {
  tensor: Tensor;
  tokens: readonly string[] | null;
  columns?: number;
  selected?: number | null;
  onPick?(row: number): void;
}) {
  const [rows, width] = tensor.shape as [number, number];
  const shown = Math.min(width, columns);
  // Wide rows are averaged into `shown` columns so every position fits.
  const values = new Float32Array(rows * shown);
  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < shown; column += 1) {
      const start = Math.floor((column * width) / shown);
      const end = Math.max(start + 1, Math.floor(((column + 1) * width) / shown));
      let sum = 0;
      for (let i = start; i < end; i += 1) sum += tensor.data[row * width + i]!;
      values[row * shown + column] = sum / (end - start);
    }
  }
  return (
    <div className={styles.sequence}>
      <ol className={styles.tokens}>
        {Array.from({ length: rows }, (_, row) => (
          <li key={row} data-selected={selected === row || undefined}>
            <button type="button" onClick={() => onPick?.(row)}>
              {tokens?.[row] ?? row + 1}
            </button>
          </li>
        ))}
      </ol>
      <MapCanvas
        values={values}
        width={shown}
        height={rows}
        scale={absMax(values) || 1}
        size={Math.min(560, shown * 3)}
        onPick={onPick ? (_x, y) => onPick(y) : undefined}
      />
    </div>
  );
}

/** Attention weights: queries down, keys across, each row summing to one. */
export function AttentionMatrix({
  values,
  queries,
  keys,
  size = 260,
  selected,
  onPick,
}: {
  values: Float32Array;
  queries: readonly string[];
  keys: readonly string[];
  size?: number;
  selected?: number | null;
  onPick?(query: number): void;
}) {
  return (
    <div className={styles.attention}>
      <div className={styles.attentionKeys} style={{ marginLeft: 72, width: size }}>
        {keys.map((key, index) => (
          <span key={index} style={{ width: size / keys.length }}>
            {key}
          </span>
        ))}
      </div>
      <div className={styles.attentionBody}>
        <ol
          className={styles.attentionQueries}
          style={{ height: (size * queries.length) / keys.length }}
        >
          {queries.map((query, index) => (
            <li key={index} data-selected={selected === index || undefined}>
              <button type="button" onClick={() => onPick?.(index)}>
                {query}
              </button>
            </li>
          ))}
        </ol>
        <MapCanvas
          values={values}
          width={keys.length}
          height={queries.length}
          scale={1}
          size={size}
          highlight={
            selected === null || selected === undefined
              ? null
              : { x: 0, y: selected, width: keys.length, height: 1 }
          }
          onPick={onPick ? (_x, y) => onPick(y) : undefined}
        />
      </div>
    </div>
  );
}

/** Predictions or scores as labeled horizontal bars, largest first. */
export function ScoreBars({
  items,
  format,
}: {
  items: { label: string; value: number; share: number; highlight?: boolean }[];
  format(value: number): string;
}) {
  return (
    <ol className={styles.scores}>
      {items.map((item) => (
        <li key={item.label} data-highlight={item.highlight || undefined}>
          <span className={styles.scoreLabel}>{item.label}</span>
          <span className={styles.scoreTrack}>
            <span
              className={styles.scoreFill}
              style={{ width: `${Math.max(0.5, item.share * 100)}%` }}
            />
          </span>
          <span className={styles.scoreValue}>{format(item.value)}</span>
        </li>
      ))}
    </ol>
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
