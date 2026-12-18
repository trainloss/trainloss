import {
  formatShape,
  type NetworkAnalysis,
  type NetworkSpec,
  type NetworkWeights,
  type ParameterTensor,
  type WeightOrigin,
} from '@trainloss/models';
import { useMemo, useState } from 'react';
import { count } from '../../../lib/format';
import { layerKind } from '../network-describe';
import { absMax, cssColor, diverging, formatValue } from './colors';
import styles from './Network.module.css';
import { MapCanvas, ScaleKey, VectorView } from './viz';

const ORIGIN_TEXT: Record<WeightOrigin, string> = {
  trained: 'Trained',
  seeded: 'Untrained',
  designed: 'Hand-set edges',
  fixed: 'Fixed wiring',
};

const MATRIX_LIMIT = 192;
const SAMPLE_CHUNKS = 96;
const CHUNK = 256;

function sizeOf(shape: readonly number[]): number {
  return shape.reduce((total, size) => total * size, 1);
}

/** Up to ~25k values spread through a tensor, without making the whole of a large one. */
function sampleValues(weights: NetworkWeights, key: string): Float32Array {
  const total = weights.size(key);
  if (total <= SAMPLE_CHUNKS * CHUNK) return weights.slice(key, 0, new Float32Array(total));
  const out = new Float32Array(SAMPLE_CHUNKS * CHUNK);
  const chunk = new Float32Array(CHUNK);
  for (let i = 0; i < SAMPLE_CHUNKS; i += 1) {
    const start = Math.floor((i * (total - CHUNK)) / (SAMPLE_CHUNKS - 1));
    out.set(weights.slice(key, start, chunk), i * CHUNK);
  }
  return out;
}

/** Rows and columns picked evenly from a matrix, so a large one fits on screen. */
function sampleMatrix(weights: NetworkWeights, key: string, rows: number, columns: number) {
  const shownRows = Math.min(rows, MATRIX_LIMIT);
  const shownColumns = Math.min(columns, MATRIX_LIMIT);
  const out = new Float32Array(shownRows * shownColumns);
  const row = new Float32Array(columns);
  for (let r = 0; r < shownRows; r += 1) {
    const source = Math.floor((r * rows) / shownRows);
    weights.slice(key, source * columns, row);
    for (let c = 0; c < shownColumns; c += 1)
      out[r * shownColumns + c] = row[Math.floor((c * columns) / shownColumns)]!;
  }
  return {
    values: out,
    rows: shownRows,
    columns: shownColumns,
    sampled: shownRows < rows || shownColumns < columns,
  };
}

function Histogram({ values }: { values: Float32Array }) {
  const bins = 48;
  const scale = absMax(values) || 1;
  const counts = new Array<number>(bins).fill(0);
  for (const value of values) {
    const bin = Math.min(bins - 1, Math.max(0, Math.floor(((value / scale + 1) / 2) * bins)));
    counts[bin]! += 1;
  }
  const top = Math.max(...counts, 1);
  return (
    <figure className={styles.histogram}>
      <svg
        viewBox={`0 0 ${bins} 40`}
        preserveAspectRatio="none"
        role="img"
        aria-label="Distribution of the values"
      >
        {counts.map((value, bin) => {
          const height = (value / top) * 40;
          const t = ((bin + 0.5) / bins) * 2 - 1;
          return (
            <rect
              key={bin}
              x={bin + 0.1}
              y={40 - height}
              width={0.8}
              height={height}
              fill={cssColor(diverging(t * 0.9))}
            />
          );
        })}
      </svg>
      <figcaption>
        <span>{formatValue(-scale)}</span>
        <span>0</span>
        <span>{formatValue(scale)}</span>
      </figcaption>
    </figure>
  );
}

function Stats({ values }: { values: Float32Array }) {
  let sum = 0;
  let min = Infinity;
  let max = -Infinity;
  for (const value of values) {
    sum += value;
    if (value < min) min = value;
    if (value > max) max = value;
  }
  const mean = sum / values.length;
  let variance = 0;
  for (const value of values) variance += (value - mean) ** 2;
  return (
    <dl className={styles.stats}>
      <div>
        <dt>Mean</dt>
        <dd>{formatValue(mean)}</dd>
      </div>
      <div>
        <dt>Spread (std)</dt>
        <dd>{formatValue(Math.sqrt(variance / values.length))}</dd>
      </div>
      <div>
        <dt>Smallest</dt>
        <dd>{formatValue(min)}</dd>
      </div>
      <div>
        <dt>Largest</dt>
        <dd>{formatValue(max)}</dd>
      </div>
    </dl>
  );
}

/** Convolution kernels: one tile per filter, for the chosen input map or as color for RGB. */
function Kernels({ weights, tensor }: { weights: NetworkWeights; tensor: ParameterTensor }) {
  const [filters, maps, height, width] = tensor.shape as [number, number, number, number];
  const [map, setMap] = useState(0);
  const shown = Math.min(filters, 96);
  const kernel = height * width;
  const values = useMemo(
    () => weights.slice(tensor.key, 0, new Float32Array(shown * maps * kernel)),
    [weights, tensor.key, shown, maps, kernel],
  );
  const scale = absMax(values);
  const color = maps === 3;
  const size = Math.max(28, Math.min(64, width * 8));
  return (
    <div className={styles.kernels}>
      {!color && maps > 1 ? (
        <label className={styles.picker}>
          Input map
          <input
            type="number"
            min={1}
            max={maps}
            value={map + 1}
            onChange={(event) =>
              setMap(Math.min(maps - 1, Math.max(0, Number(event.target.value) - 1)))
            }
          />
          <span className={styles.muted}>of {maps}</span>
        </label>
      ) : null}
      <div className={styles.grid}>
        {Array.from({ length: shown }, (_, filter) => {
          if (color) {
            return (
              <figure key={filter} className={styles.cell}>
                <RgbKernel
                  values={values.subarray(filter * 3 * kernel, (filter + 1) * 3 * kernel)}
                  width={width}
                  height={height}
                  size={size}
                />
                <figcaption>{filter + 1}</figcaption>
              </figure>
            );
          }
          const start = (filter * maps + map) * kernel;
          return (
            <figure key={filter} className={styles.cell}>
              <MapCanvas
                values={values.subarray(start, start + kernel)}
                width={width}
                height={height}
                scale={scale}
                size={size}
              />
              <figcaption>{filter + 1}</figcaption>
            </figure>
          );
        })}
      </div>
      {filters > shown ? (
        <p className={styles.more}>
          The first {shown} of {filters} filters.
        </p>
      ) : null}
      {color ? (
        <p className={styles.muted}>
          Red, green and blue kernels shown together as color, each filter scaled to its own range.
        </p>
      ) : (
        <ScaleKey scale={scale} label="Weights" />
      )}
    </div>
  );
}

function RgbKernel({
  values,
  width,
  height,
  size,
}: {
  values: Float32Array;
  width: number;
  height: number;
  size: number;
}) {
  const plane = width * height;
  const scale = absMax(values) || 1;
  const pixels = new Uint8ClampedArray(plane * 4);
  for (let i = 0; i < plane; i += 1) {
    for (let c = 0; c < 3; c += 1)
      pixels[i * 4 + c] = ((values[c * plane + i]! / scale + 1) / 2) * 255;
    pixels[i * 4 + 3] = 255;
  }
  return (
    <canvas
      className={styles.pixels}
      style={{ width: size, height: (size * height) / width }}
      width={width}
      height={height}
      ref={(canvas) => {
        const context = canvas?.getContext('2d');
        if (context) context.putImageData(new ImageData(pixels, width, height), 0, 0);
      }}
    />
  );
}

/** Kernels of a map convolution, which stores one small convolution per filter. */
function MapKernels({ weights, tensors }: { weights: NetworkWeights; tensors: ParameterTensor[] }) {
  const kernels = tensors.filter((tensor) => tensor.key.endsWith('.weight'));
  const values = kernels.map((tensor) => weights.values(tensor.key));
  const scale = Math.max(...values.map((entry) => absMax(entry)), 1e-9);
  return (
    <div className={styles.kernels}>
      <p className={styles.muted}>
        Each filter reads its own set of input maps, so each has its own small kernel stack, one row
        per map it reads.
      </p>
      <div className={styles.grid}>
        {kernels.map((tensor, filter) => {
          const [, maps, height, width] = tensor.shape as [number, number, number, number];
          const plane = height * width;
          return (
            <figure key={tensor.key} className={styles.cell}>
              <div className={styles.kernelStack}>
                {Array.from({ length: maps }, (_, map) => (
                  <MapCanvas
                    key={map}
                    values={values[filter]!.subarray(map * plane, (map + 1) * plane)}
                    width={width}
                    height={height}
                    scale={scale}
                    size={30}
                  />
                ))}
              </div>
              <figcaption>{filter + 1}</figcaption>
            </figure>
          );
        })}
      </div>
      <ScaleKey scale={scale} label="Weights" />
    </div>
  );
}

function Matrix({
  weights,
  tensor,
  spec,
}: {
  weights: NetworkWeights;
  tensor: ParameterTensor;
  spec: NetworkSpec;
}) {
  const [rows, columns] = tensor.shape as [number, number];
  const sample = useMemo(
    () => sampleMatrix(weights, tensor.key, rows, columns),
    [weights, tensor.key, rows, columns],
  );
  const scale = absMax(sample.values);
  const layer = spec.layers[tensor.layer];
  // LeNet-5's output patterns are 7 × 12 bitmaps of the characters.
  if (tensor.key.endsWith('.centers') && columns === 84) {
    return (
      <div className={styles.kernels}>
        <div className={styles.grid}>
          {Array.from({ length: rows }, (_, row) => (
            <figure key={row} className={styles.cell}>
              <MapCanvas
                values={sample.values.subarray(row * 84, (row + 1) * 84)}
                width={7}
                height={12}
                scale={scale}
                size={42}
              />
              <figcaption>{row}</figcaption>
            </figure>
          ))}
        </div>
        <p className={styles.muted}>
          Each class’s stored pattern, drawn as the 7 × 12 bitmap it encodes.
        </p>
      </div>
    );
  }
  const width = Math.min(560, Math.max(160, sample.columns * 3));
  return (
    <div className={styles.kernels}>
      <MapCanvas
        values={sample.values}
        width={sample.columns}
        height={sample.rows}
        scale={scale}
        size={width}
      />
      <p className={styles.muted}>
        {layer?.kind === 'embedding'
          ? 'One row per word, one column per feature.'
          : layer?.kind === 'recurrent'
            ? 'Rows are the gates’ units in four bands (input, forget, candidate, output for an LSTM); columns are what they read.'
            : 'One row per unit, one column per input it reads.'}
        {sample.sampled
          ? ` Every ${Math.ceil(rows / sample.rows)}th row and ${Math.ceil(columns / sample.columns)}th column is shown.`
          : ''}
      </p>
      <ScaleKey scale={scale} label="Weights" />
    </div>
  );
}

function TensorCard({
  weights,
  tensor,
  spec,
}: {
  weights: NetworkWeights;
  tensor: ParameterTensor;
  spec: NetworkSpec;
}) {
  const origin = weights.origin(tensor.key);
  const sample = useMemo(() => sampleValues(weights, tensor.key), [weights, tensor.key]);
  const total = sizeOf(tensor.shape);
  let body = null;
  if (tensor.shape.length === 4) body = <Kernels weights={weights} tensor={tensor} />;
  else if (tensor.shape.length === 2 && tensor.shape[0]! > 1)
    body = <Matrix weights={weights} tensor={tensor} spec={spec} />;
  else if (total <= 4096) body = <VectorView values={weights.values(tensor.key)} barLimit={64} />;
  return (
    <article className={styles.tensorCard}>
      <header>
        <div>
          <h4 className={styles.mono}>{tensor.key}</h4>
          <p className={styles.muted}>
            {tensor.role} · {formatShape(tensor.shape)} · {count(total)} values
            {tensor.trainable ? '' : ' · not trained'}
          </p>
        </div>
        <span className={styles.badge} data-origin={origin}>
          {ORIGIN_TEXT[origin]}
        </span>
      </header>
      <div className={styles.tensorBody}>
        <div className={styles.tensorFacts}>
          <Histogram values={sample} />
          <Stats values={sample} />
          {sample.length < total ? (
            <p className={styles.muted}>From {count(sample.length)} sampled values.</p>
          ) : null}
        </div>
        {body}
      </div>
    </article>
  );
}

interface Props {
  spec: NetworkSpec;
  analysis: NetworkAnalysis;
  weights: NetworkWeights;
  /** How the weights were made, in a sentence. */
  note: string;
}

/** The weights of each layer: kernels, matrices and their distributions. */
export function WeightsView({ spec, analysis, weights, note }: Props) {
  const layers = useMemo(() => {
    const byLayer = new Map<number, ParameterTensor[]>();
    for (const tensor of weights.parameters) {
      const list = byLayer.get(tensor.layer) ?? [];
      list.push(tensor);
      byLayer.set(tensor.layer, list);
    }
    return [...byLayer.entries()];
  }, [weights]);
  const [selected, setSelected] = useState<number | null>(null);
  const current = layers.find(([layer]) => layer === selected) ?? layers[0];
  const mapConv = current?.[1].some((tensor) => tensor.key.includes('.filters.')) ?? false;
  const [part, setPart] = useState<number | null>(null);
  const parts = current
    ? [...new Set(current[1].map((tensor) => tensor.part).filter((value) => value !== null))]
    : [];
  const shownTensors = current
    ? current[1].filter(
        (tensor) =>
          mapConv ||
          parts.length <= 1 ||
          tensor.part === null ||
          tensor.part === (part ?? parts[0]),
      )
    : [];

  return (
    <div className={styles.weightsLayout}>
      <nav className={styles.layerList} aria-label="Layers with weights">
        {layers.map(([layer, tensors]) => {
          const entry = analysis.layers[layer]!;
          const origins = new Set(tensors.map((tensor) => weights.origin(tensor.key)));
          return (
            <button
              key={layer}
              type="button"
              className={styles.layerButton}
              aria-current={current?.[0] === layer || undefined}
              onClick={() => {
                setSelected(layer);
                setPart(null);
              }}
            >
              <span className={styles.mono}>{entry.layer.name}</span>
              <span className={styles.muted}>
                {layerKind(entry)} · {count(entry.parameters)}
              </span>
              {origins.has('trained') ? (
                <span className={styles.dot} data-origin="trained" title="Trained" />
              ) : null}
            </button>
          );
        })}
      </nav>
      <section className={styles.weightsMain}>
        <header className={styles.pageHeader}>
          <div>
            <h2>Weights</h2>
            <p className={styles.muted}>{note}</p>
          </div>
        </header>
        {current ? (
          <>
            <h3 className={styles.layerHeading}>
              {analysis.layers[current[0]]!.layer.name}
              <span className={styles.muted}> · {layerKind(analysis.layers[current[0]]!)}</span>
            </h3>
            {parts.length > 1 && !mapConv ? (
              <div className={styles.segmented} role="tablist" aria-label="Part">
                {parts.map((value) => (
                  <button
                    key={value}
                    type="button"
                    role="tab"
                    aria-selected={(part ?? parts[0]) === value}
                    onClick={() => setPart(value)}
                  >
                    {analysis.layers[current[0]]!.layer.kind === 'residual'
                      ? `Block ${value! + 1}`
                      : `Layer ${value! + 1}`}
                  </button>
                ))}
              </div>
            ) : null}
            {mapConv ? <MapKernels weights={weights} tensors={current[1]} /> : null}
            {shownTensors
              .filter((tensor) => !(mapConv && tensor.key.includes('.filters.')))
              .map((tensor) => (
                <TensorCard key={tensor.key} weights={weights} tensor={tensor} spec={spec} />
              ))}
          </>
        ) : (
          <p className={styles.muted}>This network has no weights.</p>
        )}
      </section>
    </div>
  );
}
