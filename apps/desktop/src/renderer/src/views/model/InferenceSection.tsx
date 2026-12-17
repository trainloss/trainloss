import { visibleText } from '@trainloss/viz';
import { useEffect, useId, useRef, useState, type PointerEvent } from 'react';
import { Button } from '../../ui/Button';
import { count } from './describe';
import {
  HEAD_METRICS,
  lensAt,
  MAX_TRACE_TOKENS,
  niceMax,
  percent,
  type InferenceTrace,
  type LensRow,
  type Prediction,
} from './inference';
import { Chips, Rows } from './InspectorParts';
import { InstallButton } from './InstallButton';
import styles from './ModelEditor.module.css';
import type { InferenceState } from './useInference';

const PRECISION: Record<string, string> = {
  float32: 'FP32',
  bfloat16: 'BF16',
  float16: 'FP16',
};

function stateLabel(state: number): string {
  return state === 0 ? 'Input' : String(state - 1);
}

function norm(value: number): string {
  if (value < 10) return value.toFixed(2);
  if (value < 10_000) return Math.round(value).toLocaleString('en-US');
  return `${(value / 1000).toFixed(0)}K`;
}

function Predictions({ trace, items }: { trace: InferenceTrace; items: Prediction[] }) {
  return (
    <ol className={styles.bars}>
      {items.map((item) => (
        <li key={item.id}>
          <span className={styles.barLabel}>{visibleText(trace.texts.get(item.id) ?? '')}</span>
          <span className={styles.barTrack}>
            <span className={styles.bar} style={{ width: `${Math.max(1, item.prob * 100)}%` }} />
          </span>
          <span className={styles.barValue}>{percent(item.prob)}</span>
        </li>
      ))}
    </ol>
  );
}

/** Residual stream norm after each layer, one line, with a crosshair readout. */
function NormChart({ rows }: { rows: LensRow[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const width = 260;
  const height = 96;
  const left = 34;
  const right = 6;
  const top = 6;
  const bottom = 14;
  const max = niceMax(Math.max(...rows.map((row) => row.norm)));
  const x = (state: number) =>
    left + (state / Math.max(1, rows.length - 1)) * (width - left - right);
  const y = (value: number) => top + (1 - value / max) * (height - top - bottom);
  const path = rows.map((row, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(row.norm).toFixed(1)}`);
  const pick = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const local = ((event.clientX - box.left) / box.width) * width;
    const ratio = (local - left) / (width - left - right);
    setHover(Math.max(0, Math.min(rows.length - 1, Math.round(ratio * (rows.length - 1)))));
  };
  const hovered = hover === null ? null : rows[hover];
  return (
    <figure className={styles.lineChart}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Residual stream norm after each layer"
        onPointerMove={pick}
        onPointerLeave={() => setHover(null)}
      >
        {[0, max / 2, max].map((tick) => (
          <g key={tick}>
            <line className={styles.grid} x1={left} x2={width - right} y1={y(tick)} y2={y(tick)} />
            <text className={styles.tick} x={left - 4} y={y(tick) + 3} textAnchor="end">
              {tick === 0 ? '0' : norm(tick)}
            </text>
          </g>
        ))}
        <text className={styles.tick} x={left} y={height - 2}>
          Input
        </text>
        <text className={styles.tick} x={width - right} y={height - 2} textAnchor="end">
          {stateLabel(rows.length - 1)}
        </text>
        <path className={styles.line} d={path.join('')} />
        {hovered && hover !== null ? (
          <>
            <line
              className={styles.crosshair}
              x1={x(hover)}
              x2={x(hover)}
              y1={top}
              y2={height - bottom}
            />
            <circle className={styles.dot} cx={x(hover)} cy={y(hovered.norm)} r={4} />
          </>
        ) : null}
      </svg>
      <figcaption className={styles.axis}>
        {hovered && hover !== null ? (
          <span>
            <strong>{norm(hovered.norm)}</strong>{' '}
            {hover === 0 ? 'input' : `after layer ${hover - 1}`}
          </span>
        ) : (
          <span>Residual norm by layer</span>
        )}
      </figcaption>
    </figure>
  );
}

function LensTable({ rows, lens }: { rows: LensRow[]; lens: boolean }) {
  return (
    <table className={styles.table}>
      <thead>
        <tr>
          <th scope="col">Layer</th>
          {lens ? <th scope="col">Prediction</th> : null}
          {lens ? <th scope="col">Probability</th> : null}
          <th scope="col">Norm</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.state}>
            <th scope="row">{stateLabel(row.state)}</th>
            {lens ? <td className={styles.tokenCell}>{visibleText(row.text ?? '')}</td> : null}
            {lens ? <td>{row.prob === null ? '' : percent(row.prob)}</td> : null}
            <td>{norm(row.norm)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function readColor(element: Element, name: string): [number, number, number] {
  const hex = getComputedStyle(element).getPropertyValue(name).trim().replace('#', '');
  const value = Number.parseInt(hex.length === 3 ? hex.replace(/./g, '$&$&') : hex, 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

/** One head's attention: queries down, keys across, on a one-hue square-root scale. */
function AttentionMap({ trace, values }: { trace: InferenceTrace; values: Float32Array }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<{ query: number; key: number } | null>(null);
  const size = trace.tokens.length;
  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext('2d');
    if (!element || !context) return;
    element.width = size;
    element.height = size;
    const stops = [
      readColor(element, '--chart-seq-low'),
      readColor(element, '--chart-seq-mid'),
      readColor(element, '--chart-seq-high'),
    ];
    const image = context.createImageData(size, size);
    for (let i = 0; i < size * size; i += 1) {
      const t = Math.sqrt(Math.max(0, Math.min(1, values[i] ?? 0)));
      const [from, to, local] =
        t < 0.5 ? [stops[0]!, stops[1]!, t * 2] : [stops[1]!, stops[2]!, t * 2 - 1];
      for (let channel = 0; channel < 3; channel += 1) {
        image.data[i * 4 + channel] = from[channel]! + (to[channel]! - from[channel]!) * local;
      }
      image.data[i * 4 + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }, [values, size]);

  const pick = (event: PointerEvent<HTMLCanvasElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const key = Math.floor(((event.clientX - box.left) / box.width) * size);
    const query = Math.floor(((event.clientY - box.top) / box.height) * size);
    if (key >= 0 && key < size && query >= 0 && query < size) setHover({ query, key });
  };
  const token = (index: number) => visibleText(trace.tokens[index]?.text ?? '');
  return (
    <figure className={styles.heatmap}>
      <canvas
        ref={canvas}
        aria-label="Attention weights, queries by keys"
        onPointerMove={pick}
        onPointerLeave={() => setHover(null)}
      />
      <figcaption className={styles.axis}>
        {hover ? (
          <span>
            <strong>{percent(values[hover.query * size + hover.key] ?? 0)}</strong> from{' '}
            {token(hover.query)} to {token(hover.key)}
          </span>
        ) : (
          <span>Queries down, keys across, square-root scale</span>
        )}
      </figcaption>
    </figure>
  );
}

export function InferenceSection({ state }: { state: InferenceState }) {
  const id = useId();
  const { trace, position, head } = state;
  const rows = trace && position !== null ? lensAt(trace, position) : null;
  const metricIndex = (layer: number, index: number) =>
    trace ? layer * trace.headCount + index : 0;

  return (
    <>
      <section className={styles.section}>
        <label htmlFor={id} className={styles.heading}>
          Text
        </label>
        <textarea
          id={id}
          className={styles.textarea}
          spellCheck={false}
          rows={4}
          value={state.text}
          onChange={(event) => state.setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
              event.preventDefault();
              void state.run();
            }
          }}
        />
        <div className={styles.actions}>
          <Button
            variant="primary"
            disabled={state.running || !state.text.trim()}
            onClick={() => void state.run()}
          >
            {state.running ? 'Running' : 'Run'}
          </Button>
        </div>
        {state.error ? (
          <div className={styles.error}>
            <p className={styles.note}>{state.error}</p>
            <InstallButton packages={state.missingPackages} onInstalled={() => void state.run()} />
          </div>
        ) : null}
      </section>

      {trace ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>Run</h3>
          <Rows
            rows={[
              ['Device', trace.device === 'cuda' ? 'CUDA' : 'CPU'],
              ['Precision', PRECISION[trace.dtype] ?? trace.dtype],
              ['Time', `${count(trace.elapsedMs)} ms`],
              [
                'Tokens',
                trace.truncated ? `First ${MAX_TRACE_TOKENS}` : count(trace.tokens.length),
              ],
            ]}
          />
          <Chips
            items={trace.tokens.map((token, index) => ({ key: String(index), text: token.text }))}
            selected={position}
            onSelect={(index) => state.setPosition(index)}
          />
        </section>
      ) : null}

      {trace?.next ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>Next token</h3>
          <Predictions trace={trace} items={trace.next} />
        </section>
      ) : null}

      {trace && rows && position !== null ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>
            Layers at {visibleText(trace.tokens[position]?.text ?? '')}
          </h3>
          <NormChart rows={rows} />
          <LensTable rows={rows} lens={trace.lens !== null} />
        </section>
      ) : null}

      {trace ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>Heads</h3>
          <div className={styles.heatmapModes} role="tablist" aria-label="Head color">
            {HEAD_METRICS.map((option) => (
              <button
                key={option.id}
                type="button"
                role="tab"
                aria-selected={state.metric === option.id}
                onClick={() => state.setMetric(option.id)}
              >
                {option.label}
              </button>
            ))}
          </div>
          {head ? (
            <>
              <h4 className={styles.subheading}>
                Layer {head.layer}, head {head.index}
              </h4>
              <Rows
                rows={[
                  [
                    'Spread',
                    (trace.heads.spread[metricIndex(head.layer, head.index)] ?? 0).toFixed(2),
                  ],
                  [
                    'Previous token',
                    percent(trace.heads.previous[metricIndex(head.layer, head.index)] ?? 0),
                  ],
                  [
                    'First token',
                    percent(trace.heads.first[metricIndex(head.layer, head.index)] ?? 0),
                  ],
                ]}
              />
              {state.attention ? <AttentionMap trace={trace} values={state.attention} /> : null}
            </>
          ) : null}
        </section>
      ) : null}
    </>
  );
}
