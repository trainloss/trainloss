import {
  countParameters,
  formatParameters,
  LANDMARK_MODELS,
  networkLandmarkFor,
  specFromConfig,
  summarizeTensors,
  type ArchitectureSpec,
  type Component,
  type LandmarkModel,
} from '@trainloss/models';
import type { ElementTarget } from '@trainloss/viz';
import { useEffect, useMemo, useState } from 'react';
import { hubSource, type ModelInfo } from '@shared/models';
import { errorMessage, invoke } from '../../lib/bridge';
import { EmptyState } from '../../ui/EmptyState';
import { ArchitectureCanvas, type ViewMode, type WeightStatus } from './ArchitectureCanvas';
import {
  count,
  formatBytes,
  formatTokens,
  specRows,
  targetDetails,
  targetName,
  tensorsFor,
  type DetailRow,
} from './describe';
import styles from './ModelEditor.module.css';
import { InferenceSection } from './InferenceSection';
import { NetworkEditor } from './NetworkEditor';
import { TokenizerSection } from './TokenizerSection';
import { useInference, type InferenceState } from './useInference';
import { useTokenizer } from './useTokenizer';
import { WeightsSection } from './WeightsSection';

const COMPONENT_LABELS: Record<Component | 'other', string> = {
  embedding: 'Embeddings',
  attention: 'Attention',
  mlp: 'MLP',
  norm: 'Norms',
  head: 'Heads',
  other: 'Other',
};

function Rows({ rows }: { rows: DetailRow[] }) {
  return (
    <dl className={styles.rows}>
      {rows.map(([label, value]) => (
        <div key={label} className={styles.row}>
          <dt>{label}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function ParameterBreakdown({ counts, total }: { counts: Record<string, number>; total: number }) {
  const entries = Object.entries(counts).filter(([, value]) => value > 0);
  return (
    <div>
      <div className={styles.bar} role="img" aria-label="Parameters by component">
        {entries.map(([component, value]) => (
          <span
            key={component}
            data-component={component}
            style={{ width: `${(value / total) * 100}%` }}
          />
        ))}
      </div>
      <dl className={styles.rows}>
        {entries.map(([component, value]) => (
          <div key={component} className={styles.row}>
            <dt>
              <span className={styles.swatch} data-component={component} />
              {COMPONENT_LABELS[component as Component]}
            </dt>
            <dd>
              {formatParameters(value)} · {((value / total) * 100).toFixed(1)}%
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function SourceSection({ landmark }: { landmark: LandmarkModel }) {
  const rows: DetailRow[] = [
    ['Organization', landmark.organization],
    ['Released', String(landmark.released)],
  ];
  if (landmark.trainingTokens)
    rows.push(['Training tokens', formatTokens(landmark.trainingTokens)]);
  rows.push(['Training data', landmark.trainingData]);
  if (landmark.license) rows.push(['License', landmark.license]);
  return (
    <section className={styles.section}>
      <h3 className={styles.heading}>Source</h3>
      <Rows rows={rows} />
      <ul className={styles.links}>
        {landmark.source ? (
          <li>
            <a href={landmark.source.url} target="_blank" rel="noreferrer">
              {landmark.source.title}
            </a>
          </li>
        ) : null}
        <li>
          <a href={`https://huggingface.co/${landmark.id}`} target="_blank" rel="noreferrer">
            huggingface.co/{landmark.id}
          </a>
        </li>
      </ul>
    </section>
  );
}

function Inspector({
  spec,
  info,
  infoError,
  landmark,
  selected,
  mode,
  weightStatus,
  onRetryWeights,
  tokenizer,
  inference,
}: {
  spec: ArchitectureSpec;
  info: ModelInfo | null;
  infoError: string | null;
  landmark: LandmarkModel | undefined;
  selected: ElementTarget | null;
  mode: ViewMode;
  weightStatus: WeightStatus;
  onRetryWeights(): void;
  tokenizer: ReturnType<typeof useTokenizer>;
  inference: InferenceState;
}) {
  const stored = useMemo(
    () => (info && info.tensors.length ? summarizeTensors(info.tensors, spec) : null),
    [info, spec],
  );
  const counted = useMemo(() => countParameters(spec), [spec]);
  const total = stored?.total ?? counted.total;
  const components = stored?.components ?? counted.components;
  const selectedTensors = selected && info ? tensorsFor(selected, info.tensors, spec) : [];
  const weightBytes = info?.files
    .filter((file) => file.name.endsWith('.safetensors'))
    .reduce((sum, file) => sum + file.size, 0);
  const dtypes = info ? [...new Set(info.tensors.map((tensor) => tensor.dtype))] : [];

  return (
    <aside className={styles.inspector} aria-label="Model details">
      {mode === 'tokenizer' ? (
        <TokenizerSection
          state={tokenizer.state}
          onText={tokenizer.setText}
          onSelect={tokenizer.select}
          onRetry={tokenizer.retry}
        />
      ) : null}
      {mode === 'inference' ? <InferenceSection state={inference} /> : null}
      {selected && mode !== 'tokenizer' ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>{targetName(selected, spec)}</h3>
          <Rows rows={targetDetails(selected, spec)} />
          {selectedTensors.length && mode === 'architecture' ? (
            <ul className={styles.tensors}>
              {selectedTensors.map((tensor) => (
                <li key={tensor.name}>
                  <span className={styles.tensorName} title={tensor.name}>
                    {tensor.name}
                  </span>
                  <span className={styles.tensorShape}>
                    {tensor.shape.join(' × ')} {tensor.dtype}
                  </span>
                </li>
              ))}
            </ul>
          ) : null}
        </section>
      ) : null}

      {mode === 'weights' && info ? (
        <WeightsSection
          info={info}
          tensors={selectedTensors}
          status={weightStatus}
          onRetry={onRetryWeights}
        />
      ) : null}

      <section className={styles.section}>
        <h3 className={styles.heading}>Parameters</h3>
        <p className={styles.total}>{count(total)}</p>
        <ParameterBreakdown counts={components} total={total} />
      </section>

      <section className={styles.section}>
        <h3 className={styles.heading}>Architecture</h3>
        <Rows rows={specRows(spec)} />
      </section>

      <section className={styles.section}>
        <h3 className={styles.heading}>Checkpoint</h3>
        {info ? (
          <Rows
            rows={[
              ['Tensors', count(info.tensors.length)],
              ['Data types', dtypes.join(', ') || 'None'],
              ['Weight files', weightBytes ? formatBytes(weightBytes) : 'None'],
              ['Tokenizer', info.hasTokenizer ? 'Included' : 'Not included'],
              ...(info.revision ? ([['Revision', info.revision.slice(0, 12)]] as DetailRow[]) : []),
            ]}
          />
        ) : (
          <p className={styles.note}>{infoError ?? 'Reading'}</p>
        )}
      </section>

      {landmark ? <SourceSection landmark={landmark} /> : null}
    </aside>
  );
}

export function ModelEditor({ source }: { source: string }) {
  const network = networkLandmarkFor(source);
  if (network) return <NetworkEditor landmark={network} />;
  return <TransformerEditor source={source} />;
}

function TransformerEditor({ source }: { source: string }) {
  const landmark = LANDMARK_MODELS.find((model) => hubSource(model.id) === source);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [selected, setSelected] = useState<ElementTarget | null>(null);
  const [mode, setMode] = useState<ViewMode>('architecture');
  const [weightStatus, setWeightStatus] = useState<WeightStatus>({ state: 'idle' });
  const [weightAttempt, setWeightAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    invoke('models:inspect', source).then(
      (result) => {
        if (!cancelled) setInfo(result);
      },
      (error: unknown) => {
        if (!cancelled) setInfoError(errorMessage(error));
      },
    );
    return () => {
      cancelled = true;
    };
  }, [source]);

  // A landmark's built-in configuration matches the Hub copy, and using it from the start
  // avoids rebuilding the view when the Hub answers.
  const config = landmark?.config ?? info?.config ?? null;
  const parsed = useMemo((): { spec: ArchitectureSpec | null; error: string | null } => {
    if (!config) return { spec: null, error: null };
    try {
      return { spec: specFromConfig(config), error: null };
    } catch (error) {
      return { spec: null, error: errorMessage(error) };
    }
  }, [config]);

  const tokenizer = useTokenizer(info, parsed.spec);
  const inference = useInference(info, mode === 'inference' ? selected : null);

  if (!parsed.spec) {
    // Architectures without a transformer configuration are drawn from their tensors.
    if (info?.tensors.length) {
      const reason = info.config
        ? 'TrainLoss has no description of this architecture'
        : 'The model has no config.json';
      return <NetworkEditor info={info} reason={reason} />;
    }
    if (infoError) return <EmptyState message={infoError} />;
    if (info && !info.config) {
      return <EmptyState message="The model has no config.json or safetensors weights" />;
    }
    if (parsed.error) {
      return <EmptyState message={`${parsed.error}, and no safetensors weights to draw it from`} />;
    }
    return <EmptyState message="Reading model" />;
  }

  return (
    <div className={styles.editor}>
      <ArchitectureCanvas
        spec={parsed.spec}
        info={info}
        mode={mode}
        weightStatus={weightStatus}
        selected={selected}
        onSelect={setSelected}
        onModeChange={setMode}
        onWeightStatus={setWeightStatus}
        weightAttempt={weightAttempt}
        tokens={tokenizer.state.trace?.tokens ?? null}
        selectedToken={tokenizer.state.selected}
        tokenVector={tokenizer.vector}
        onSelectToken={tokenizer.select}
        inference={inference.view}
      />
      <Inspector
        spec={parsed.spec}
        info={info}
        infoError={infoError}
        landmark={landmark}
        selected={selected}
        mode={mode}
        weightStatus={weightStatus}
        onRetryWeights={() => setWeightAttempt((value) => value + 1)}
        tokenizer={tokenizer}
        inference={inference}
      />
    </div>
  );
}
