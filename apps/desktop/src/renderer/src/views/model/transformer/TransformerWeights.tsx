import { useEffect, useMemo, useState } from 'react';
import type { ModelInfo, ModelTensor } from '@shared/models';
import { errorMessage } from '../../../lib/bridge';
import { missingPackagesOf } from '../../../state/engine';
import { count, formatBytes } from '../describe';
import { InstallButton } from '../InstallButton';
import styles from '../network/Network.module.css';
import { loadStats, type TensorStats } from '../weights';
import { TensorDetails } from '../WeightsSection';
import own from './Transformer.module.css';

interface Group {
  key: string;
  label: string;
  tensors: ModelTensor[];
}

/** Tensors grouped by the layer their name points to, embeddings first and the head last. */
export function groupTensors(tensors: ModelTensor[]): Group[] {
  const embeddings: ModelTensor[] = [];
  const layers = new Map<number, ModelTensor[]>();
  const rest: ModelTensor[] = [];
  for (const tensor of tensors) {
    const match = /\.(\d+)\./.exec(tensor.name);
    if (match) {
      const layer = Number(match[1]);
      const list = layers.get(layer) ?? [];
      list.push(tensor);
      layers.set(layer, list);
    } else if (/embed|wte|wpe|tok_|position/.test(tensor.name)) embeddings.push(tensor);
    else rest.push(tensor);
  }
  const groups: Group[] = [];
  if (embeddings.length) groups.push({ key: 'embed', label: 'Embeddings', tensors: embeddings });
  for (const [layer, list] of [...layers.entries()].sort((a, b) => a[0] - b[0])) {
    groups.push({ key: `layer-${layer}`, label: `Layer ${layer + 1}`, tensors: list });
  }
  if (rest.length) groups.push({ key: 'rest', label: 'Final norm and output', tensors: rest });
  return groups;
}

function GroupView({ info, group }: { info: ModelInfo; group: Group }) {
  const [stats, setStats] = useState<{ key: string; values: TensorStats[] } | null>(null);
  const [failure, setFailure] = useState<{
    key: string;
    message: string;
    packages: string[];
  } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const attemptKey = `${group.key}:${attempt}`;
  const problem = failure && failure.key === attemptKey ? failure : null;
  useEffect(() => {
    let cancelled = false;
    loadStats(info, group.tensors).then(
      (values) => !cancelled && setStats({ key: group.key, values }),
      (error: unknown) =>
        !cancelled &&
        setFailure({
          key: `${group.key}:${attempt}`,
          message: errorMessage(error),
          packages: missingPackagesOf(error),
        }),
    );
    return () => {
      cancelled = true;
    };
  }, [info, group, attempt]);
  if (problem) {
    return (
      <div className={own.problem}>
        <p className={styles.muted}>{problem.message}</p>
        <InstallButton
          packages={problem.packages}
          onInstalled={() => setAttempt((value) => value + 1)}
        />
      </div>
    );
  }
  if (!stats || stats.key !== group.key)
    return <p className={styles.muted}>Reading {group.tensors.length} tensors…</p>;
  return (
    <div className={own.tensorGrid}>
      {stats.values.map((entry) => {
        const tensor = group.tensors.find((candidate) => candidate.name === entry.name)!;
        return (
          <article key={entry.name} className={own.tensorCard}>
            <h4 title={entry.name}>{entry.name.split('.').slice(-3).join('.')}</h4>
            <p>
              {entry.shape.join(' × ')} · {entry.dtype} · {count(entry.count)} values
            </p>
            <TensorDetails info={info} tensor={tensor} stats={entry} />
          </article>
        );
      })}
    </div>
  );
}

/** The checkpoint's tensors, layer by layer: distributions and block heat maps. */
export function TransformerWeights({ info }: { info: ModelInfo | null }) {
  const groups = useMemo(() => (info ? groupTensors(info.tensors) : []), [info]);
  const [selected, setSelected] = useState<string | null>(null);
  const current = groups.find((group) => group.key === selected) ?? groups[0];
  if (!info) return <p className={styles.muted}>Reading the model…</p>;
  if (!groups.length) return <p className={styles.muted}>This model has no weight files.</p>;
  const bytes = info.files
    .filter((file) => file.name.endsWith('.safetensors'))
    .reduce((sum, file) => sum + file.size, 0);
  return (
    <div className={styles.weightsLayout}>
      <nav className={styles.layerList} aria-label="Layers">
        {groups.map((group) => (
          <button
            key={group.key}
            type="button"
            className={styles.layerButton}
            aria-current={current?.key === group.key || undefined}
            onClick={() => setSelected(group.key)}
          >
            <span>{group.label}</span>
            <span className={styles.muted}>
              {group.tensors.length} tensors ·{' '}
              {count(
                group.tensors.reduce(
                  (sum, tensor) => sum + tensor.shape.reduce((a, b) => a * b, 1),
                  0,
                ),
              )}
            </span>
          </button>
        ))}
      </nav>
      <section className={styles.weightsMain}>
        <header className={styles.pageHeader}>
          <div>
            <h2>Weights</h2>
            <p className={styles.muted}>
              The trained values in the checkpoint ({formatBytes(bytes)}), read from disk one layer
              at a time. Each matrix is drawn in blocks: the RMS of a block shows where the weights
              are large, the mean shows their sign.
            </p>
          </div>
        </header>
        {current ? (
          <>
            <h3 className={styles.layerHeading}>{current.label}</h3>
            <GroupView info={info} group={current} />
          </>
        ) : null}
      </section>
    </div>
  );
}
