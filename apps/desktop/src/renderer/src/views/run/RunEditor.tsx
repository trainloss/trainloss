import { useEffect, useId, useRef, useState } from 'react';
import { runName } from '@shared/runs';
import { errorMessage, invoke, subscribe } from '../../lib/bridge';
import { count } from '../../lib/format';
import { relativeTo } from '../../lib/paths';
import { useWorkspace } from '../../state/workspace';
import { EmptyState } from '../../ui/EmptyState';
import { LineChart } from './LineChart';
import styles from './RunEditor.module.css';
import { formatStep, RunSeries } from './series';

/** Reads again at most this often while a run is being written. */
const FOLLOW_MS = 1000;

function isUnder(path: string, root: string): boolean {
  return path === root || path.startsWith(`${root}\\`) || path.startsWith(`${root}/`);
}

/** Records of a run, read as they are written. */
function useRun(source: string) {
  const data = useRef(new RunSeries());
  const [version, setVersion] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let offset = 0;
    let reading = false;
    let again = false;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const read = async () => {
      if (reading) {
        again = true;
        return;
      }
      reading = true;
      try {
        for (;;) {
          const chunk = await invoke('runs:read', source, offset);
          if (cancelled) return;
          if (chunk.reset) data.current = new RunSeries();
          data.current.add(chunk.rows);
          offset = chunk.offset;
          if (!chunk.more) break;
        }
        setError(null);
        setVersion((value) => value + 1);
      } catch (reason) {
        if (!cancelled) setError(errorMessage(reason));
      } finally {
        reading = false;
        if (!cancelled) setLoaded(true);
        if (again && !cancelled) {
          again = false;
          schedule();
        }
      }
    };

    const schedule = () => {
      timer ??= setTimeout(() => {
        timer = null;
        void read();
      }, FOLLOW_MS);
    };

    void read();
    const unsubscribe = subscribe('fs:changed', ({ paths }) => {
      if (paths.some((path) => isUnder(path, source))) schedule();
    });
    return () => {
      cancelled = true;
      unsubscribe();
      if (timer) clearTimeout(timer);
    };
  }, [source]);

  return { series: data.current, version, error, loaded };
}

export function RunEditor({ source }: { source: string }) {
  const smoothingId = useId();
  const root = useWorkspace((state) => state.workspace?.root ?? null);
  const { series, version, error, loaded } = useRun(source);
  const [smoothing, setSmoothing] = useState(0.6);

  const metrics = [...series.metrics.entries()];
  const xLabel = series.xField ?? 'Record';
  let lastStep: number | null = null;
  for (const [, values] of metrics) {
    const last = values.x[values.x.length - 1];
    if (last !== undefined && (lastStep === null || last > lastStep)) lastStep = last;
  }

  if (error && !metrics.length) return <EmptyState message={error} />;

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <h2 className={styles.title} title={source}>
          {runName(source)}
        </h2>
        <dl className={styles.facts}>
          <div>
            <dt>Records</dt>
            <dd>{count(series.rows)}</dd>
          </div>
          {lastStep !== null ? (
            <div>
              <dt>Last {xLabel}</dt>
              <dd>{formatStep(lastStep)}</dd>
            </div>
          ) : null}
          <div>
            <dt>Metrics</dt>
            <dd>{count(metrics.length)}</dd>
          </div>
          <div>
            <dt>Source</dt>
            <dd>{root ? relativeTo(root, source) || source : source}</dd>
          </div>
        </dl>
        <label className={styles.control} htmlFor={smoothingId}>
          Smoothing
          <span className={styles.slider}>
            <input
              id={smoothingId}
              type="range"
              min={0}
              max={0.99}
              step={0.01}
              value={smoothing}
              onChange={(event) => setSmoothing(Number(event.target.value))}
            />
            <output htmlFor={smoothingId}>{smoothing.toFixed(2)}</output>
          </span>
        </label>
        {error ? <p className={styles.error}>{error}</p> : null}
      </header>
      {loaded && !metrics.length ? <p className={styles.empty}>No records</p> : null}
      <div className={styles.grid}>
        {metrics.map(([name, values]) => (
          <LineChart
            key={name}
            name={name}
            series={values}
            version={version}
            smoothing={smoothing}
            xLabel={xLabel}
          />
        ))}
      </div>
    </div>
  );
}
