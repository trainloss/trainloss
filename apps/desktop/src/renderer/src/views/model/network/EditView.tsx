import {
  analyzeNetwork,
  describeAblations,
  describeChanges,
  EDITABLE_FIELDS,
  formatShape,
  insertLayer,
  INSERT_KINDS,
  patchLayer,
  planPass,
  removeLayer,
  type Ablations,
  type InsertKind,
  type NetworkAnalysis,
  type NetworkLayer,
  type NetworkSpec,
  type PlannedStep,
} from '@trainloss/models';
import { Plus, RotateCcw, Trash2 } from 'lucide-react';
import { useMemo, useState } from 'react';
import { useDraft } from '../../../lib/useDraft';
import { count } from '../../../lib/format';
import { IconButton } from '../../../ui/IconButton';
import { layerKind } from '../network-describe';
import styles from './Network.module.css';

const ACTIVATIONS = [
  'relu',
  'tanh',
  'scaled-tanh',
  'sigmoid',
  'gelu',
  'threshold',
  'softmax',
  'linear',
] as const;

const SELECTS: Record<string, readonly string[]> = {
  activation: ACTIVATIONS,
  op: ['max', 'average', 'subsample', 'batch', 'layer', 'local-response'],
  cell: ['lstm', 'gru', 'simple'],
  norm: ['post', 'pre'],
  bias: ['map', 'unit', 'none'],
};

const OPTION_LABELS: Record<string, string> = {
  relu: 'ReLU',
  tanh: 'tanh',
  'scaled-tanh': 'Scaled tanh',
  sigmoid: 'Sigmoid',
  gelu: 'GELU',
  threshold: 'Threshold',
  softmax: 'Softmax',
  linear: 'None',
  rbf: 'Distance (RBF)',
  max: 'Max',
  average: 'Average',
  subsample: 'Subsample',
  batch: 'Batch',
  layer: 'Layer',
  'local-response': 'Local response',
  lstm: 'LSTM',
  gru: 'GRU',
  simple: 'Simple RNN',
  post: 'After each add',
  pre: 'Before each part',
  map: 'One per map',
  unit: 'One per unit',
  none: 'None',
};

/** Parses "1, 4-6" into unit indices from 0. */
export function parseUnits(text: string, limit: number): number[] {
  const units = new Set<number>();
  for (const part of text.split(/[,\s]+/)) {
    if (!part) continue;
    const range = /^(\d+)\s*-\s*(\d+)$/.exec(part);
    if (range) {
      const start = Number(range[1]);
      const end = Number(range[2]);
      for (
        let unit = Math.min(start, end);
        unit <= Math.max(start, end) && unit <= limit;
        unit += 1
      ) {
        units.add(unit - 1);
      }
    } else if (/^\d+$/.test(part)) {
      const unit = Number(part);
      if (unit >= 1 && unit <= limit) units.add(unit - 1);
    }
  }
  return [...units].sort((a, b) => a - b);
}

export function formatUnits(units: readonly number[]): string {
  const parts: string[] = [];
  let start: number | null = null;
  let previous: number | null = null;
  for (const unit of [...units].sort((a, b) => a - b)) {
    if (start !== null && previous !== null && unit === previous + 1) {
      previous = unit;
      continue;
    }
    if (start !== null)
      parts.push(start === previous ? `${start + 1}` : `${start + 1}-${previous! + 1}`);
    start = unit;
    previous = unit;
  }
  if (start !== null)
    parts.push(start === previous ? `${start + 1}` : `${start + 1}-${previous! + 1}`);
  return parts.join(', ');
}

function Field({
  layer,
  field,
  onPatch,
}: {
  layer: NetworkLayer;
  field: { key: string; label: string };
  onPatch(patch: Record<string, unknown>): void;
}) {
  const value = (layer as unknown as Record<string, unknown>)[field.key];
  if (field.key === 'shape' && layer.kind === 'input') {
    return (
      <span className={styles.shapeFields}>
        {layer.shape.map((size, axis) => (
          <input
            key={axis}
            type="number"
            min={1}
            max={4096}
            className={styles.numberField}
            aria-label={['Channels', 'Height', 'Width'][axis] ?? `Axis ${axis + 1}`}
            value={size}
            onChange={(event) => {
              const next = layer.shape.slice();
              next[axis] = Math.max(1, Math.round(Number(event.target.value) || 1));
              // Square images stay square.
              if (layer.shape.length === 3 && axis > 0) next[axis === 1 ? 2 : 1] = next[axis]!;
              onPatch({ shape: next });
            }}
          />
        ))}
      </span>
    );
  }
  if (field.key === 'bias' && layer.kind === 'dense') {
    return (
      <input
        type="checkbox"
        aria-label="Bias"
        checked={layer.bias ?? true}
        disabled={layer.activation === 'rbf'}
        onChange={(event) => onPatch({ bias: event.target.checked })}
      />
    );
  }
  const options = SELECTS[field.key];
  if (options) {
    let choices = options;
    if (field.key === 'op')
      choices =
        layer.kind === 'pool'
          ? ['max', 'average', 'subsample']
          : ['batch', 'layer', 'local-response'];
    if (field.key === 'activation' && layer.kind === 'dense' && layer.activation === 'rbf')
      choices = [...options, 'rbf'];
    const current = typeof value === 'string' ? value : field.key === 'bias' ? 'map' : 'linear';
    return (
      <select
        className={styles.selectField}
        aria-label={field.label}
        value={current}
        onChange={(event) => {
          const next = event.target.value;
          onPatch({
            [field.key]: field.key === 'activation' && next === 'linear' ? undefined : next,
          });
        }}
      >
        {choices.map((option) => (
          <option key={option} value={option}>
            {OPTION_LABELS[option] ?? option}
          </option>
        ))}
      </select>
    );
  }
  const fallback = field.key === 'stride' ? (layer.kind === 'pool' ? layer.size : 1) : 0;
  return (
    <input
      type="number"
      min={field.key === 'padding' ? 0 : 1}
      max={200_000}
      className={styles.numberField}
      aria-label={field.label}
      value={typeof value === 'number' ? value : fallback}
      onChange={(event) =>
        onPatch({
          [field.key]: Math.max(
            field.key === 'padding' ? 0 : 1,
            Math.round(Number(event.target.value) || 0),
          ),
        })
      }
    />
  );
}

/** Steps whose units can be switched off in a way the generated code can repeat. */
export function silenceable(spec: NetworkSpec, step: PlannedStep): boolean {
  const layer = spec.layers[step.layer]!;
  if (layer.kind === 'input') return false;
  // nn.LSTM runs its stacked layers together, so only the last one's output can be changed.
  if (layer.kind === 'recurrent') return step.part === layer.layers - 1;
  return true;
}

/** Steps that may be skipped: same shape out as in, and expressible in the code. */
export function skippable(
  spec: NetworkSpec,
  analysis: NetworkAnalysis,
  step: PlannedStep,
): boolean {
  const layer = spec.layers[step.layer]!;
  const entry = analysis.layers[step.layer]!;
  if (layer.kind === 'input' || layer.kind === 'embedding' || layer.kind === 'recurrent')
    return false;
  if (layer.kind === 'residual') {
    const out = layer.width * layer.expansion;
    return step.part! > 0 || (layer.stride === 1 && entry.input?.[0] === out);
  }
  if (layer.kind === 'transformer') return true;
  return Boolean(entry.input && entry.input.join() === entry.output.join() && !entry.sequence);
}

function UnitsField({
  units,
  limit,
  label,
  onChange,
}: {
  units: readonly number[];
  limit: number;
  label: string;
  onChange(units: number[]): void;
}) {
  const [text, setText] = useDraft(formatUnits(units));
  return (
    <input
      className={styles.unitsField}
      value={text}
      placeholder="Off, e.g. 1, 3-4"
      title={`${label} to switch off, from 1 to ${limit}, such as 1, 3-4`}
      aria-label={`${label} to switch off`}
      onChange={(event) => setText(event.target.value)}
      onBlur={() => onChange(parseUnits(text, limit))}
      onKeyDown={(event) => {
        if (event.key === 'Enter') onChange(parseUnits(text, limit));
      }}
    />
  );
}

interface Props {
  original: NetworkSpec;
  spec: NetworkSpec;
  ablations: Ablations;
  onSpec(spec: NetworkSpec): void;
  onAblations(ablations: Ablations): void;
  onReset(): void;
  /** Says what changes for the model's weights when layers change. */
  weightsNote: string;
}

/** The network's settings, to change, ablate and compare with the published design. */
export function EditView({
  original,
  spec,
  ablations,
  onSpec,
  onAblations,
  onReset,
  weightsNote,
}: Props) {
  const [draft, setDraft] = useDraft(spec);
  const [insertAt, setInsertAt] = useState<number | null>(null);

  const checked = useMemo(() => {
    try {
      return { analysis: analyzeNetwork(draft), error: null };
    } catch (error) {
      return { analysis: null, error: error instanceof Error ? error.message : String(error) };
    }
  }, [draft]);
  const baseline = useMemo(() => analyzeNetwork(original), [original]);
  const changes = useMemo(() => describeChanges(original, draft), [original, draft]);
  const analysis = checked.analysis;
  const plan = useMemo(() => (analysis ? planPass(draft) : []), [analysis, draft]);
  const headSteps = new Set(
    plan.filter((step) => draft.layers[step.layer]!.kind === 'transformer').map((step) => step.id),
  );
  const ablationLines = describeAblations(ablations, headSteps);

  const apply = (next: NetworkSpec) => {
    setDraft(next);
    try {
      analyzeNetwork(next);
      onSpec(next);
    } catch {
      // Kept as a draft until the shapes fit again.
    }
  };

  const toggleSkip = (id: string) => {
    const skipped = ablations.skipped.includes(id)
      ? ablations.skipped.filter((entry) => entry !== id)
      : [...ablations.skipped, id];
    onAblations({ ...ablations, skipped });
  };

  const setSilenced = (id: string, units: number[]) => {
    const silenced = { ...ablations.silenced };
    if (units.length) silenced[id] = units;
    else delete silenced[id];
    onAblations({ ...ablations, silenced });
  };

  return (
    <div className={styles.page}>
      <header className={styles.pageHeader}>
        <div>
          <h2>Edit and ablate</h2>
          <p className={styles.muted}>
            Change layer settings to build a variant, or switch parts off to see what they
            contribute. The Structure, Pass, Weights and Code tabs all use these settings.{' '}
            {weightsNote}
          </p>
        </div>
        <button
          type="button"
          className={styles.toggle}
          disabled={!changes.length && !ablationLines.length}
          onClick={() => {
            setDraft(original);
            onReset();
          }}
        >
          <RotateCcw size={13} strokeWidth={1.8} />
          Back to the published design
        </button>
      </header>

      <section className={styles.summary}>
        <dl className={styles.stats}>
          <div>
            <dt>Parameters</dt>
            <dd>
              {count(baseline.total)}
              {analysis && analysis.total !== baseline.total ? ` → ${count(analysis.total)}` : ''}
            </dd>
          </div>
          <div>
            <dt>Layer changes</dt>
            <dd>{changes.length}</dd>
          </div>
          <div>
            <dt>Ablations</dt>
            <dd>{ablationLines.length}</dd>
          </div>
        </dl>
        {checked.error ? (
          <p className={styles.error}>{checked.error}. Fix it to use this version.</p>
        ) : null}
        {changes.length || ablationLines.length ? (
          <ul className={styles.changes}>
            {changes.map((change) => (
              <li key={change}>{change}</li>
            ))}
            {ablationLines.map((line) => (
              <li key={line} data-ablation>
                {line}
              </li>
            ))}
          </ul>
        ) : null}
      </section>

      <table className={styles.editTable}>
        <thead>
          <tr>
            <th scope="col">Layer</th>
            <th scope="col">Settings</th>
            <th scope="col">Output</th>
            <th scope="col">Parameters</th>
            <th scope="col">Ablation</th>
            <th scope="col" aria-label="Layer actions" />
          </tr>
        </thead>
        <tbody>
          {draft.layers.map((layer, index) => {
            const entry = analysis?.layers[index];
            const steps = plan.filter((step) => step.layer === index);
            const fields = EDITABLE_FIELDS[layer.kind];
            const units = entry
              ? layer.kind === 'transformer'
                ? layer.heads
                : ((entry.sequence ? entry.output[entry.output.length - 1] : entry.output[0]) ?? 0)
              : 0;
            return (
              <tr key={`${layer.name}-${index}`}>
                <th scope="row">
                  <span className={styles.layerName}>{layer.name}</span>
                  <span className={styles.layerKind}>{entry ? layerKind(entry) : layer.kind}</span>
                </th>
                <td>
                  <div className={styles.fields}>
                    {fields.length ? (
                      fields.map((field) => (
                        <label key={field.key} className={styles.fieldLabel}>
                          <span>{field.label}</span>
                          <Field
                            layer={layer}
                            field={field}
                            onPatch={(patch) => apply(patchLayer(draft, index, patch))}
                          />
                        </label>
                      ))
                    ) : (
                      <span className={styles.muted}>No settings</span>
                    )}
                  </div>
                </td>
                <td className={styles.mono}>{entry ? formatShape(entry.output) : '—'}</td>
                <td className={styles.mono}>{entry ? count(entry.parameters) : '—'}</td>
                <td>
                  {analysis
                    ? steps.map((step) => {
                        const canSkip = skippable(draft, analysis, step);
                        const canSilence = silenceable(draft, step);
                        if (!canSkip && !canSilence) return null;
                        return (
                          <div key={step.id} className={styles.ablation}>
                            {steps.length > 1 ? (
                              <span className={styles.part}>{step.part! + 1}</span>
                            ) : null}
                            {canSkip ? (
                              <label className={styles.check}>
                                <input
                                  type="checkbox"
                                  checked={ablations.skipped.includes(step.id)}
                                  onChange={() => toggleSkip(step.id)}
                                />
                                Skip
                              </label>
                            ) : null}
                            {canSilence ? (
                              <UnitsField
                                units={ablations.silenced[step.id] ?? []}
                                limit={units}
                                label={
                                  layer.kind === 'transformer'
                                    ? 'Heads'
                                    : entry?.output.length === 3
                                      ? 'Maps'
                                      : 'Units'
                                }
                                onChange={(next) => setSilenced(step.id, next)}
                              />
                            ) : null}
                          </div>
                        );
                      })
                    : null}
                </td>
                <td>
                  <div className={styles.rowActions}>
                    {layer.kind !== 'input' && !(layer.kind === 'embedding' && index === 0) ? (
                      <IconButton
                        label={`Remove ${layer.name}`}
                        size="sm"
                        onClick={() => apply(removeLayer(draft, index))}
                      >
                        <Trash2 size={13} strokeWidth={1.8} />
                      </IconButton>
                    ) : null}
                    {insertAt === index ? (
                      <select
                        className={styles.selectField}
                        aria-label="Layer to add"
                        autoFocus
                        defaultValue=""
                        onBlur={() => setInsertAt(null)}
                        onChange={(event) => {
                          const kind = event.target.value as InsertKind;
                          setInsertAt(null);
                          if (!kind) return;
                          const channels =
                            entry && entry.output.length === 3 ? entry.output[0]! : null;
                          apply(insertLayer(draft, index, kind, channels));
                        }}
                      >
                        <option value="">Add after…</option>
                        {INSERT_KINDS.map((option) => (
                          <option key={option.kind} value={option.kind}>
                            {option.label}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <IconButton
                        label={`Add a layer after ${layer.name}`}
                        size="sm"
                        onClick={() => setInsertAt(index)}
                      >
                        <Plus size={13} strokeWidth={1.8} />
                      </IconButton>
                    )}
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
