import { useEffect, useMemo, useRef, useState } from 'react';
import type { ModelInfo, ModelTensor } from '@shared/models';
import { errorMessage, invoke } from '../../lib/bridge';
import { notifyError } from '../../state/notifications';
import { Button } from '../../ui/Button';
import type { WeightStatus } from './ArchitectureCanvas';
import { count } from './describe';
import styles from './ModelEditor.module.css';
import { loadMatrix, loadStats, type BlockMatrix, type TensorStats } from './weights';

const MAX_TENSORS = 8;

function number(value: number | null, digits = 4): string {
  if (value === null) return 'Not finite';
  if (value !== 0 && (Math.abs(value) < 1e-3 || Math.abs(value) >= 1e4)) {
    return value.toExponential(2);
  }
  return value.toFixed(digits);
}

function Histogram({ stats }: { stats: TensorStats }) {
  const { counts, min, max } = stats.histogram;
  // Weight distributions have long tails; a log scale keeps the tails visible.
  const scaled = counts.map((value) => Math.log1p(value));
  const peak = Math.max(1, ...scaled);
  const width = 260;
  const height = 48;
  const barWidth = width / counts.length;
  return (
    <figure className={styles.histogram}>
      <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" role="img">
        <title>Distribution of values, counts on a log scale</title>
        {scaled.map((value, index) => {
          const barHeight = (value / peak) * height;
          return (
            <rect
              key={index}
              x={index * barWidth + 0.25}
              y={height - barHeight}
              width={Math.max(0.5, barWidth - 0.5)}
              height={barHeight}
            />
          );
        })}
      </svg>
      <figcaption className={styles.axis}>
        <span>{number(min, 3)}</span>
        <span>Log count</span>
        <span>{number(max, 3)}</span>
      </figcaption>
    </figure>
  );
}

type HeatmapKind = 'rms' | 'mean';

/**
 * Draws one value per block. RMS shows magnitude from dark to amber; the mean keeps its
 * sign, negative in orange and positive in cyan.
 */
function Heatmap({ matrix }: { matrix: BlockMatrix }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [kind, setKind] = useState<HeatmapKind>('rms');
  useEffect(() => {
    const element = canvas.current;
    const context = element?.getContext('2d');
    if (!element || !context) return;
    element.width = matrix.cols;
    element.height = matrix.rows;
    const image = context.createImageData(matrix.cols, matrix.rows);
    const values = kind === 'rms' ? matrix.rms : matrix.means;
    const scale = (kind === 'rms' ? matrix.rmsMax : matrix.absMax) || 1;
    for (let i = 0; i < values.length; i += 1) {
      const t = Math.max(-1, Math.min(1, (values[i] ?? 0) / scale));
      const strength = kind === 'rms' ? t : Math.sqrt(Math.abs(t));
      const [r, g, b] =
        kind === 'rms' ? [255, 196, 120] : t >= 0 ? [111, 211, 255] : [255, 138, 92];
      image.data[i * 4] = 11 + (r - 11) * strength;
      image.data[i * 4 + 1] = 14 + (g - 14) * strength;
      image.data[i * 4 + 2] = 19 + (b - 19) * strength;
      image.data[i * 4 + 3] = 255;
    }
    context.putImageData(image, 0, 0);
  }, [matrix, kind]);
  return (
    <figure className={styles.heatmap}>
      <div className={styles.heatmapModes} role="tablist" aria-label="Block value">
        {(['rms', 'mean'] as const).map((option) => (
          <button
            key={option}
            type="button"
            role="tab"
            aria-selected={kind === option}
            onClick={() => setKind(option)}
          >
            {option === 'rms' ? 'RMS' : 'Mean'}
          </button>
        ))}
      </div>
      <canvas ref={canvas} aria-label={`Block ${kind === 'rms' ? 'RMS' : 'means'} of the matrix`} />
      <figcaption className={styles.axis}>
        <span>
          {matrix.rows} × {matrix.cols} blocks of {matrix.shape.join(' × ')}
        </span>
        <span>{kind === 'rms' ? number(matrix.rmsMax, 3) : `±${number(matrix.absMax, 3)}`}</span>
      </figcaption>
    </figure>
  );
}

function TensorDetails({
  info,
  tensor,
  stats,
}: {
  info: ModelInfo;
  tensor: ModelTensor;
  stats: TensorStats;
}) {
  const [matrix, setMatrix] = useState<BlockMatrix | null>(null);
  const [error, setError] = useState<string | null>(null);
  const isMatrix = tensor.shape.length >= 2;

  useEffect(() => {
    if (!isMatrix) return;
    let cancelled = false;
    loadMatrix(info, tensor).then(
      (result) => !cancelled && setMatrix(result),
      (reason: unknown) => !cancelled && setError(errorMessage(reason)),
    );
    return () => {
      cancelled = true;
    };
  }, [info, tensor, isMatrix]);

  return (
    <div className={styles.tensorDetails}>
      <dl className={styles.rows}>
        <div className={styles.row}>
          <dt>Mean</dt>
          <dd>{number(stats.mean)}</dd>
        </div>
        <div className={styles.row}>
          <dt>Standard deviation</dt>
          <dd>{number(stats.std)}</dd>
        </div>
        <div className={styles.row}>
          <dt>Range</dt>
          <dd>
            {number(stats.min, 3)} to {number(stats.max, 3)}
          </dd>
        </div>
        <div className={styles.row}>
          <dt>L2 norm</dt>
          <dd>{number(stats.l2, 2)}</dd>
        </div>
        <div className={styles.row}>
          <dt>Zeros</dt>
          <dd>{(stats.zeroFraction * 100).toFixed(2)}%</dd>
        </div>
        {stats.nonFinite ? (
          <div className={styles.row}>
            <dt>Not finite</dt>
            <dd>{count(stats.nonFinite)}</dd>
          </div>
        ) : null}
      </dl>
      <Histogram stats={stats} />
      {matrix ? <Heatmap matrix={matrix} /> : null}
      {error ? <p className={styles.note}>{error}</p> : null}
    </div>
  );
}

/** Loads statistics for one set of tensors. Keyed by the set, so it starts fresh. */
function TensorStatsList({ info, tensors }: { info: ModelInfo; tensors: ModelTensor[] }) {
  const [stats, setStats] = useState<TensorStats[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(tensors[0]?.name ?? null);

  useEffect(() => {
    let cancelled = false;
    loadStats(info, tensors).then(
      (result) => !cancelled && setStats(result),
      (reason: unknown) => !cancelled && setError(errorMessage(reason)),
    );
    return () => {
      cancelled = true;
    };
  }, [info, tensors]);

  if (error) return <p className={styles.note}>{error}</p>;
  if (!stats) return <p className={styles.note}>Reading tensors</p>;
  return (
    <ul className={styles.tensorStats}>
      {stats.map((entry) => {
        const tensor = tensors.find((candidate) => candidate.name === entry.name)!;
        const expanded = open === entry.name;
        return (
          <li key={entry.name}>
            <button
              type="button"
              className={styles.tensorToggle}
              aria-expanded={expanded}
              onClick={() => setOpen(expanded ? null : entry.name)}
            >
              <span className={styles.tensorName} title={entry.name}>
                {entry.name}
              </span>
              <span className={styles.tensorShape}>
                {entry.shape.join(' × ')} {entry.dtype}
              </span>
            </button>
            {expanded ? <TensorDetails info={info} tensor={tensor} stats={entry} /> : null}
          </li>
        );
      })}
    </ul>
  );
}

export function WeightsSection({
  info,
  tensors,
  status,
}: {
  info: ModelInfo;
  tensors: ModelTensor[];
  status: WeightStatus;
}) {
  const [installing, setInstalling] = useState(false);
  const key = tensors
    .slice(0, MAX_TENSORS)
    .map((tensor) => tensor.name)
    .join('|');
  // Recomputed only when the set of tensors changes, so the list does not reload.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const shown = useMemo(() => tensors.slice(0, MAX_TENSORS), [key]);

  const install = async (pkg: string) => {
    setInstalling(true);
    try {
      await invoke('engine:install', [pkg]);
    } catch (reason) {
      notifyError(reason);
    } finally {
      setInstalling(false);
    }
  };

  return (
    <section className={styles.section}>
      <h3 className={styles.heading}>Weights</h3>
      {status.state === 'loading' ? (
        <p className={styles.note}>
          {count(status.loaded)} of {count(status.total)} layers read
        </p>
      ) : null}
      {status.state === 'error' ? (
        <div className={styles.error}>
          <p className={styles.note}>{status.message}</p>
          {status.missingPackage ? (
            <Button disabled={installing} onClick={() => void install(status.missingPackage!)}>
              {installing ? 'Installing' : `Install ${status.missingPackage}`}
            </Button>
          ) : null}
        </div>
      ) : null}
      {shown.length ? <TensorStatsList key={key} info={info} tensors={shown} /> : null}
      {tensors.length > MAX_TENSORS ? (
        <p className={styles.note}>
          First {MAX_TENSORS} of {count(tensors.length)} tensors
        </p>
      ) : null}
    </section>
  );
}
