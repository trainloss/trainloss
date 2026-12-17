import { useState } from 'react';
import { count } from '../../lib/format';
import styles from './DatasetEditor.module.css';
import { binLabel } from './profile';

/** A column with a 4px rounded top, square at the baseline. */
function column(x: number, y: number, width: number, base: number): string {
  const radius = Math.min(4, width / 2, base - y);
  return [
    `M${x},${base}`,
    `V${y + radius}`,
    `Q${x},${y} ${x + radius},${y}`,
    `H${x + width - radius}`,
    `Q${x + width},${y} ${x + width},${y + radius}`,
    `V${base}`,
    'Z',
  ].join('');
}

/** Documents by length in characters, in power-of-two bins. */
export function LengthChart({ edges, counts }: { edges: number[]; counts: number[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const used = counts.map((value, index) => (value > 0 ? index : -1)).filter((index) => index >= 0);
  if (!used.length) return null;
  const first = used[0]!;
  const last = used[used.length - 1]!;
  const bins = Array.from({ length: last - first + 1 }, (_, i) => first + i);
  const width = 640;
  const height = 140;
  const bottom = 18;
  const gap = 2;
  const slot = width / bins.length;
  const barWidth = Math.min(24, slot - gap);
  const peak = Math.max(...counts);
  const range = (index: number) => {
    const low = edges[index] ?? 0;
    if (index === 0) return 'no characters';
    const high = edges[index + 1];
    return high === undefined
      ? `${binLabel(low)} or more characters`
      : `${binLabel(low)} to ${binLabel(high)} characters`;
  };
  return (
    <figure className={styles.chart}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Documents by length">
        <line
          className={styles.baseline}
          x1={0}
          x2={width}
          y1={height - bottom}
          y2={height - bottom}
        />
        {bins.map((index, position) => {
          const value = counts[index] ?? 0;
          const x = position * slot + (slot - barWidth) / 2;
          const top = height - bottom - (value / peak) * (height - bottom - 8);
          return (
            <g
              key={index}
              onPointerEnter={() => setHover(index)}
              onPointerLeave={() => setHover(null)}
            >
              <rect className={styles.hit} x={position * slot} y={0} width={slot} height={height} />
              {value > 0 ? (
                <path
                  className={hover === index ? styles.columnActive : styles.column}
                  d={column(x, top, barWidth, height - bottom)}
                />
              ) : null}
            </g>
          );
        })}
        {[0, Math.floor((bins.length - 1) / 2), bins.length - 1].map((position) => (
          <text
            key={position}
            className={styles.tick}
            x={position * slot + slot / 2}
            y={height - 4}
            textAnchor="middle"
          >
            {binLabel(edges[bins[position]!] ?? 0)}
          </text>
        ))}
      </svg>
      <figcaption className={styles.caption}>
        {hover === null ? (
          'Documents by length in characters'
        ) : (
          <>
            <strong>{count(counts[hover] ?? 0)}</strong> documents with {range(hover)}
          </>
        )}
      </figcaption>
    </figure>
  );
}
