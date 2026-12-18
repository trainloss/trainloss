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
  type NetworkLandmark,
} from '@trainloss/models';
import type { ElementTarget } from '@trainloss/viz';
import { useEffect, useMemo, useState } from 'react';
import { hubSource, parseModelSource, type ModelInfo } from '@shared/models';
import { errorMessage, invoke } from '../../lib/bridge';
import {
  NO_TRANSFORMER_ABLATIONS,
  useModelEdits,
  type TransformerAblations,
} from '../../state/model-edits';
import { EmptyState } from '../../ui/EmptyState';
import { ArchitectureCanvas } from './ArchitectureCanvas';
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
import { ModelShell, rememberedTab, rememberTab, type ModelTab } from './ModelShell';
import { NetworkWorkbench, type WorkbenchModel } from './network/NetworkWorkbench';
import { NetworkEditor } from './NetworkEditor';
import { NOTEBOOK_MODEL_PREFIX } from './ModelBanner';
import { NotebookModelEditor } from './NotebookModel';
import { PapersView } from './PapersView';
import { TokenizerPage } from './transformer/TokenizerPage';
import { TransformerCode } from './transformer/TransformerCode';
import {
  configProblems,
  describeConfigChanges,
  describeTransformerAblations,
  fitTransformerAblations,
  TransformerEdit,
} from './transformer/TransformerEdit';
import { PRESETS, TransformerPass } from './transformer/TransformerPass';
import { TransformerWeights } from './transformer/TransformerWeights';
import { WeightsTab } from './transformer/WeightsTab';
import { useTokenizer } from './useTokenizer';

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
    ['Repository', landmark.id],
  ];
  if (landmark.trainingTokens)
    rows.push(['Training tokens', formatTokens(landmark.trainingTokens)]);
  rows.push(['Training data', landmark.trainingData]);
  if (landmark.license) rows.push(['License', landmark.license]);
  return (
    <section className={styles.section}>
      <h3 className={styles.heading}>Source</h3>
      <Rows rows={rows} />
    </section>
  );
}

function Inspector({
  spec,
  info,
  infoError,
  landmark,
  selected,
  edited,
}: {
  spec: ArchitectureSpec;
  info: ModelInfo | null;
  infoError: string | null;
  landmark: LandmarkModel | undefined;
  selected: ElementTarget | null;
  /** True when the spec has edited settings, so the checkpoint's tensors no longer fit it. */
  edited: boolean;
}) {
  const stored = useMemo(
    () => (info && info.tensors.length && !edited ? summarizeTensors(info.tensors, spec) : null),
    [info, spec, edited],
  );
  const counted = useMemo(() => countParameters(spec), [spec]);
  const total = stored?.total ?? counted.total;
  const components = stored?.components ?? counted.components;
  const selectedTensors =
    selected && info && !edited ? tensorsFor(selected, info.tensors, spec) : [];
  const weightBytes = info?.files
    .filter((file) => file.name.endsWith('.safetensors'))
    .reduce((sum, file) => sum + file.size, 0);
  const dtypes = info ? [...new Set(info.tensors.map((tensor) => tensor.dtype))] : [];

  return (
    <aside className={styles.inspector} aria-label="Model details">
      {selected ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>{targetName(selected, spec)}</h3>
          <Rows rows={targetDetails(selected, spec)} />
          {selectedTensors.length ? (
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

      <section className={styles.section}>
        <h3 className={styles.heading}>Parameters</h3>
        <p className={styles.total}>{count(total)}</p>
        <ParameterBreakdown counts={components} total={total} />
      </section>

      <section className={styles.section}>
        <h3 className={styles.heading}>Architecture</h3>
        <Rows rows={specRows(spec)} />
        {edited ? <p className={styles.note}>Edited in the Edit tab.</p> : null}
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

function landmarkModel(source: string, landmark: NetworkLandmark): WorkbenchModel {
  const facts: DetailRow[] = [
    ['Input', landmark.input],
    ['Output', landmark.output],
  ];
  if (landmark.reported) facts.push(['Reported', landmark.reported]);
  return {
    source,
    id: landmark.id,
    name: landmark.name,
    spec: landmark.network,
    facts,
    about: [
      ['Organization', landmark.organization],
      ['Released', String(landmark.released)],
      ['Training data', landmark.trainingData],
    ],
    note: landmark.note,
    papers: true,
  };
}

export function ModelEditor({ source }: { source: string }) {
  if (source.startsWith(NOTEBOOK_MODEL_PREFIX)) return <NotebookModelEditor source={source} />;
  return <BuiltInOrHubEditor source={source} />;
}

function BuiltInOrHubEditor({ source }: { source: string }) {
  const network = networkLandmarkFor(source);
  const model = useMemo(() => (network ? landmarkModel(source, network) : null), [source, network]);
  if (model) return <NetworkWorkbench model={model} />;
  return <TransformerEditor source={source} />;
}

function hubRepo(source: string): string | null {
  try {
    const parsed = parseModelSource(source);
    return parsed.kind === 'hub' ? parsed.repo : null;
  } catch {
    return null;
  }
}

const NO_OVERRIDES: Record<string, unknown> = {};

function TransformerEditor({ source }: { source: string }) {
  const landmark = LANDMARK_MODELS.find((model) => hubSource(model.id) === source);
  const repo = hubRepo(source);
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [selected, setSelected] = useState<ElementTarget | null>(null);
  const [tab, setTab] = useState<ModelTab>(() => rememberedTab(source));
  const [text, setText] = useState(PRESETS[0]!.text);
  const edits = useModelEdits((state) => state.bySource[source]);
  const update = useModelEdits((state) => state.update);
  const reset = useModelEdits((state) => state.reset);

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

  const overrides = (edits?.config as Record<string, unknown> | undefined) ?? NO_OVERRIDES;
  const editedCheck = useMemo(
    () =>
      config && Object.keys(overrides).length ? configProblems({ ...config, ...overrides }) : null,
    [config, overrides],
  );
  const editedSpec = editedCheck && !editedCheck.problems.length ? editedCheck.spec : null;
  const spec = editedSpec ?? parsed.spec;
  const ablations = useMemo(
    (): TransformerAblations =>
      spec
        ? fitTransformerAblations(edits?.transformerAblations ?? NO_TRANSFORMER_ABLATIONS, spec)
        : NO_TRANSFORMER_ABLATIONS,
    [edits?.transformerAblations, spec],
  );
  const changes = useMemo(
    () => (config ? describeConfigChanges(config, overrides) : []),
    [config, overrides],
  );
  const ablationLines = useMemo(() => describeTransformerAblations(ablations), [ablations]);

  const tokenizer = useTokenizer(info, parsed.spec);

  if (!parsed.spec || !spec || !config) {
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

  const name = landmark?.name ?? repo ?? info?.source.split(/[\\/]/).pop() ?? 'Model';
  const toggleHead = (layer: number, head: number) => {
    const current = ablations.heads[String(layer)] ?? [];
    const next = current.includes(head)
      ? current.filter((entry) => entry !== head)
      : [...current, head].sort((a, b) => a - b);
    const heads = { ...ablations.heads };
    if (next.length) heads[String(layer)] = next;
    else delete heads[String(layer)];
    update(source, { transformerAblations: { ...ablations, heads } });
  };

  const tabs: ModelTab[] = ['structure', 'pass', 'weights', 'tokenizer', 'edit', 'code', 'papers'];

  return (
    <ModelShell
      tabs={tabs}
      active={tab}
      onTab={(next) => {
        setTab(next);
        rememberTab(source, next);
      }}
      badges={{ edit: changes.length + ablationLines.length }}
      status={
        changes.length
          ? 'Edited settings: the model runs untrained'
          : ablationLines.length
            ? 'Ablations on'
            : null
      }
    >
      {tab === 'structure' ? (
        <div className={styles.editor}>
          <ArchitectureCanvas
            spec={spec}
            info={editedSpec ? null : info}
            mode="architecture"
            weightStatus={{ state: 'idle' }}
            selected={selected}
            onSelect={setSelected}
            onModeChange={() => undefined}
            onWeightStatus={() => undefined}
            weightAttempt={0}
            tokens={null}
            selectedToken={null}
            tokenVector={null}
            onSelectToken={() => undefined}
            inference={null}
            showModes={false}
          />
          <Inspector
            spec={spec}
            info={info}
            infoError={infoError}
            landmark={landmark}
            selected={selected}
            edited={Boolean(editedSpec)}
          />
        </div>
      ) : null}
      {tab === 'pass' ? (
        <TransformerPass
          info={info}
          spec={spec}
          config={editedSpec ? overrides : null}
          ablations={ablations}
          onToggleHead={toggleHead}
          text={text}
          onText={setText}
        />
      ) : null}
      {tab === 'weights' ? (
        parsed.spec ? (
          <WeightsTab spec={parsed.spec} info={info} />
        ) : (
          <TransformerWeights info={info} />
        )
      ) : null}
      {tab === 'tokenizer' ? <TokenizerPage tokenizer={tokenizer} /> : null}
      {tab === 'edit' ? (
        <TransformerEdit
          config={config}
          overrides={overrides}
          ablations={ablations}
          onOverrides={(next) => update(source, { config: next })}
          onAblations={(next) => update(source, { transformerAblations: next })}
          onReset={() => reset(source)}
        />
      ) : null}
      {tab === 'code' ? (
        <TransformerCode
          info={info}
          title={name}
          repo={repo}
          causal={spec.stack === 'decoder'}
          overrides={editedSpec ? overrides : NO_OVERRIDES}
          ablations={ablations}
          text={text}
          changes={changes}
          ablationLines={ablationLines}
        />
      ) : null}
      {tab === 'papers' ? <PapersView modelId={landmark?.id ?? repo ?? ''} name={name} /> : null}
    </ModelShell>
  );
}
