import {
  analyzeNetwork,
  EDITABLE_FIELDS,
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
import { Plus, Trash2 } from 'lucide-react';
import { useMemo, useState } from 'react';
import { useDraft } from '../../../lib/useDraft';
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

export function Field({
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

export function UnitsField({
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
  spec: NetworkSpec;
  analysis: NetworkAnalysis;
  /** The layer to edit, by index in the spec. */
  index: number;
  ablations: Ablations;
  onSpec(spec: NetworkSpec): void;
  onAblations(ablations: Ablations): void;
  /** Called after the layer is removed, so the selection can go. */
  onRemoved(): void;
}

/**
 * One layer's settings, to change; its units or the whole layer, to switch off; and
 * layers to add after it or to remove. A change that no longer fits the shapes stays a
 * draft until it does.
 */
export function LayerSettings({
  spec,
  analysis,
  index,
  ablations,
  onSpec,
  onAblations,
  onRemoved,
}: Props) {
  const [draft, setDraft] = useDraft(spec);
  const [adding, setAdding] = useState(false);
  const problem = useMemo(() => {
    try {
      analyzeNetwork(draft);
      return null;
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
  }, [draft]);
  const plan = useMemo(() => planPass(spec), [spec]);
  const layer = draft.layers[index];
  const entry = analysis.layers[index];
  if (!layer) return null;
  const fields = EDITABLE_FIELDS[layer.kind];
  const steps = plan.filter((step) => step.layer === index);
  const units = entry
    ? layer.kind === 'transformer'
      ? layer.heads
      : ((entry.sequence ? entry.output[entry.output.length - 1] : entry.output[0]) ?? 0)
    : 0;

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

  const setSilenced = (id: string, next: number[]) => {
    const silenced = { ...ablations.silenced };
    if (next.length) silenced[id] = next;
    else delete silenced[id];
    onAblations({ ...ablations, silenced });
  };

  return (
    <div className={styles.layerSettings}>
      {fields.length ? (
        <div className={styles.layerFields}>
          {fields.map((field) => (
            <label key={field.key} className={styles.layerField}>
              <span>{field.label}</span>
              <Field
                layer={layer}
                field={field}
                onPatch={(patch) => apply(patchLayer(draft, index, patch))}
              />
            </label>
          ))}
        </div>
      ) : (
        <p className={styles.muted}>This layer has no settings to change.</p>
      )}
      {problem ? <p className={styles.error}>{problem}. Fix it to use this version.</p> : null}
      {steps.map((step) => {
        const canSkip = skippable(spec, analysis, step);
        const canSilence = silenceable(spec, step);
        if (!canSkip && !canSilence) return null;
        return (
          <div key={step.id} className={styles.ablation}>
            {steps.length > 1 ? <span className={styles.part}>{step.part! + 1}</span> : null}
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
            {canSilence ? <span className={styles.muted}>Switch off</span> : null}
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
      })}
      <div className={styles.rowActions}>
        {adding ? (
          <select
            className={styles.selectField}
            aria-label="Layer to add"
            autoFocus
            defaultValue=""
            onBlur={() => setAdding(false)}
            onChange={(event) => {
              const kind = event.target.value as InsertKind;
              setAdding(false);
              if (!kind) return;
              const channels = entry && entry.output.length === 3 ? entry.output[0]! : null;
              apply(insertLayer(draft, index, kind, channels));
            }}
          >
            <option value="">Add after this layer…</option>
            {INSERT_KINDS.map((option) => (
              <option key={option.kind} value={option.kind}>
                {option.label}
              </option>
            ))}
          </select>
        ) : (
          <button type="button" className={styles.toggle} onClick={() => setAdding(true)}>
            <Plus size={13} strokeWidth={1.8} />
            Add a layer after
          </button>
        )}
        {layer.kind !== 'input' && !(layer.kind === 'embedding' && index === 0) ? (
          <button
            type="button"
            className={styles.toggle}
            onClick={() => {
              apply(removeLayer(draft, index));
              onRemoved();
            }}
          >
            <Trash2 size={13} strokeWidth={1.8} />
            Remove
          </button>
        ) : null}
      </div>
    </div>
  );
}
