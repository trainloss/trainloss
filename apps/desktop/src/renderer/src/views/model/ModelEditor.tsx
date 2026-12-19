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
import { ArchitectureCanvas, type WeightStatus } from './ArchitectureCanvas';
import { rememberedMode, rememberMode, type ViewMode } from './CanvasOverlay';
import {
  count,
  formatBytes,
  formatTokens,
  targetDetails,
  targetName,
  tensorsFor,
  type DetailRow,
} from './describe';
import { Rows } from './InspectorParts';
import styles from './ModelEditor.module.css';
import { NetworkWorkbench, type WorkbenchModel } from './network/NetworkWorkbench';
import { NetworkEditor } from './NetworkEditor';
import { NOTEBOOK_MODEL_PREFIX } from './ModelBanner';
import { NotebookModelEditor } from './NotebookModel';
import { PapersSection } from './PapersView';
import { SidePanel } from './SidePanel';
import { TokenizerSection } from './TokenizerSection';
import { TransformerExport } from './transformer/TransformerCode';
import {
  ArchitectureSettings,
  configProblems,
  describeConfigChanges,
  describeTransformerAblations,
  fitTransformerAblations,
  toggledHead,
  toggledSkip,
} from './transformer/TransformerEdit';
import { passView } from './transformer/pass-view';
import { TransformerPassNote } from './transformer/PassNote';
import { PRESETS, TransformerPassOverlay, useTransformerPass } from './transformer/TransformerPass';
import { useTokenizer } from './useTokenizer';
import { WeightsSection } from './WeightsSection';
import { tip } from '../../ui/Tooltip';

const COMPONENT_LABELS: Record<Component | 'other', string> = {
  embedding: 'Embeddings',
  attention: 'Attention',
  mlp: 'MLP',
  norm: 'Norms',
  head: 'Heads',
  other: 'Other',
};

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

interface InspectorProps {
  spec: ArchitectureSpec;
  info: ModelInfo | null;
  infoError: string | null;
  landmark: LandmarkModel | undefined;
  name: string;
  repo: string | null;
  selected: ElementTarget | null;
  mode: ViewMode;
  weightStatus: WeightStatus;
  onRetryWeights(): void;
  tokenizer: ReturnType<typeof useTokenizer>;
  config: Record<string, unknown>;
  overrides: Record<string, unknown>;
  /** True when the settings are edited, so the checkpoint's tensors no longer fit. */
  edited: boolean;
  ablations: TransformerAblations;
  changes: string[];
  ablationLines: string[];
  onOverrides(overrides: Record<string, unknown>): void;
  onAblations(ablations: TransformerAblations): void;
  onReset(): void;
}

/** The model panel: what is selected, the editable settings, export, and the facts. */
function Inspector({
  spec,
  info,
  infoError,
  landmark,
  name,
  repo,
  selected,
  mode,
  weightStatus,
  onRetryWeights,
  tokenizer,
  config,
  overrides,
  edited,
  ablations,
  changes,
  ablationLines,
  onOverrides,
  onAblations,
  onReset,
}: InspectorProps) {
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
  const headOff =
    selected?.kind === 'head' && selected.layer !== null && selected.index !== null
      ? (ablations.heads[String(selected.layer)] ?? []).includes(selected.index)
      : false;

  return (
    <>
      {mode === 'tokenizer' ? (
        <TokenizerSection
          state={tokenizer.state}
          onText={tokenizer.setText}
          onSelect={tokenizer.select}
          onRetry={tokenizer.retry}
        />
      ) : null}
      {selected && mode !== 'tokenizer' ? (
        <section className={styles.section}>
          <h3 className={styles.heading}>{targetName(selected, spec)}</h3>
          <Rows rows={targetDetails(selected, spec)} />
          {selectedTensors.length && mode !== 'weights' ? (
            <ul className={styles.tensors}>
              {selectedTensors.map((tensor) => (
                <li key={tensor.name}>
                  <span className={styles.tensorName} {...tip(tensor.name, { overflow: true })}>
                    {tensor.name}
                  </span>
                  <span className={styles.tensorShape}>
                    {tensor.shape.join(' × ')} {tensor.dtype}
                  </span>
                </li>
              ))}
            </ul>
          ) : null}
          {selected.layer !== null ? (
            <div className={styles.toggles}>
              {selected.kind === 'head' && selected.index !== null ? (
                <button
                  type="button"
                  className={styles.toggle}
                  aria-pressed={headOff}
                  onClick={() =>
                    onAblations(toggledHead(ablations, selected.layer!, selected.index!))
                  }
                >
                  {headOff ? 'Switch this head back on' : 'Switch this head off'}
                </button>
              ) : null}
              <button
                type="button"
                className={styles.toggle}
                aria-pressed={ablations.skip.includes(selected.layer)}
                onClick={() => onAblations(toggledSkip(ablations, selected.layer!))}
              >
                {ablations.skip.includes(selected.layer)
                  ? `Run layer ${selected.layer + 1} again`
                  : `Skip layer ${selected.layer + 1}`}
              </button>
            </div>
          ) : null}
        </section>
      ) : null}

      {mode === 'weights' && info && !edited ? (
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

      <ArchitectureSettings
        config={config}
        overrides={overrides}
        ablations={ablations}
        onOverrides={onOverrides}
        onAblations={onAblations}
        onReset={onReset}
      />

      <TransformerExport
        info={info}
        title={name}
        repo={repo}
        causal={spec.stack === 'decoder'}
        overrides={edited ? overrides : NO_OVERRIDES}
        ablations={ablations}
        text={tokenizer.state.text}
        changes={changes}
        ablationLines={ablationLines}
      />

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
      <PapersSection modelId={landmark?.id ?? repo ?? ''} />
    </>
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
  const [mode, setMode] = useState<ViewMode>(() => rememberedMode(source));
  const [weightStatus, setWeightStatus] = useState<WeightStatus>({ state: 'idle' });
  const [weightAttempt, setWeightAttempt] = useState(0);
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

  // One text feeds the tokenizer, the pass and the exported code. Typing it shows the
  // tokens where the model reads them.
  const tokenizer = useTokenizer(info, parsed.spec);
  const text = tokenizer.state.text;
  useEffect(() => {
    if (!text) tokenizer.setText(PRESETS[0]!.text);
    // Only when the model opens.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const pass = useTransformerPass({
    info,
    spec: editedSpec ?? parsed.spec,
    config: editedSpec ? overrides : null,
    ablations,
    text,
    setText: tokenizer.setText,
    active: mode === 'pass',
  });
  const shown = useMemo(() => passView(pass.trace, pass.step), [pass.trace, pass.step]);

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
  const setAblations = (next: TransformerAblations) =>
    update(source, { transformerAblations: next });

  return (
    <div className={styles.editor}>
      <ArchitectureCanvas
        spec={spec}
        info={info}
        edited={Boolean(editedSpec)}
        mode={mode}
        onModeChange={(next) => {
          setMode(next);
          rememberMode(source, next);
        }}
        weightStatus={weightStatus}
        onWeightStatus={setWeightStatus}
        weightAttempt={weightAttempt}
        selected={selected}
        onSelect={setSelected}
        tokens={
          mode === 'tokenizer' || mode === 'pass' ? (tokenizer.state.trace?.tokens ?? null) : null
        }
        selectedToken={tokenizer.state.selected}
        tokenVector={tokenizer.vector}
        onSelectToken={tokenizer.select}
        inference={shown.view}
        progress={shown.progress}
        focus={pass.focus}
        onPick={pass.pick}
        note={<TransformerPassNote pass={pass} spec={spec} />}
      >
        {mode === 'pass' ? <TransformerPassOverlay pass={pass} ablations={ablations} /> : null}
      </ArchitectureCanvas>
      <SidePanel>
        <Inspector
          spec={spec}
          info={info}
          infoError={infoError}
          landmark={landmark}
          name={name}
          repo={repo}
          selected={selected}
          mode={mode}
          weightStatus={weightStatus}
          onRetryWeights={() => setWeightAttempt((value) => value + 1)}
          tokenizer={tokenizer}
          config={config}
          overrides={overrides}
          edited={Boolean(editedSpec)}
          ablations={ablations}
          changes={changes}
          ablationLines={ablationLines}
          onOverrides={(next) => update(source, { config: next })}
          onAblations={setAblations}
          onReset={() => reset(source)}
        />
      </SidePanel>
    </div>
  );
}
