import {
  countParameters,
  specFromConfig,
  type ArchitectureSpec,
  type ModelConfig,
} from '@trainloss/models';
import { RotateCcw } from 'lucide-react';
import type { TransformerAblations } from '../../../state/model-edits';
import { count } from '../describe';
import styles from '../network/Network.module.css';
import own from './Transformer.module.css';

interface Field {
  /** Names the setting goes by in different families; the first one the config has is used. */
  keys: string[];
  label: string;
  kind: 'number' | 'boolean' | 'choice';
  options?: string[];
  /** Shown when the config leaves the value out. */
  fallback?: string;
}

const FIELDS: Field[] = [
  { keys: ['num_hidden_layers', 'n_layer', 'num_layers'], label: 'Layers', kind: 'number' },
  {
    keys: ['num_attention_heads', 'n_head', 'encoder_attention_heads'],
    label: 'Attention heads',
    kind: 'number',
  },
  { keys: ['num_key_value_heads'], label: 'Key and value heads', kind: 'number' },
  { keys: ['hidden_size', 'n_embd', 'd_model'], label: 'Width (hidden size)', kind: 'number' },
  {
    keys: ['intermediate_size', 'n_inner', 'ffn_dim', 'encoder_ffn_dim'],
    label: 'Feed-forward width',
    kind: 'number',
    fallback: '4 × width',
  },
  { keys: ['max_position_embeddings', 'n_positions'], label: 'Context length', kind: 'number' },
  { keys: ['vocab_size'], label: 'Vocabulary', kind: 'number' },
  { keys: ['rope_theta'], label: 'Rotary base (θ)', kind: 'number' },
  {
    keys: ['hidden_act', 'activation_function'],
    label: 'Activation',
    kind: 'choice',
    options: ['silu', 'gelu', 'gelu_new', 'relu', 'tanh'],
  },
  { keys: ['tie_word_embeddings'], label: 'Shared input and output embeddings', kind: 'boolean' },
];

function fieldKey(config: ModelConfig, field: Field): string | null {
  return field.keys.find((key) => key in config) ?? null;
}

function show(value: unknown, fallback?: string): string {
  if (value === null || value === undefined) return fallback ?? 'not set';
  if (typeof value === 'boolean') return value ? 'yes' : 'no';
  return typeof value === 'number' ? value.toLocaleString('en-US') : String(value);
}

/** The settings changed from the checkpoint's, in words. */
export function describeConfigChanges(
  config: ModelConfig,
  overrides: Record<string, unknown>,
): string[] {
  const lines: string[] = [];
  for (const field of FIELDS) {
    const key = fieldKey(config, field);
    if (!key || !(key in overrides)) continue;
    lines.push(
      `${field.label}: ${show(overrides[key], field.fallback)} instead of ${show(config[key], field.fallback)}`,
    );
  }
  return lines;
}

/** The ablations in words, with layers and heads counted from 1. */
export function describeTransformerAblations(ablations: TransformerAblations): string[] {
  const lines = ablations.skip
    .slice()
    .sort((a, b) => a - b)
    .map((layer) => `Layer ${layer + 1} is skipped: the stream passes through unchanged`);
  for (const [layer, heads] of Object.entries(ablations.heads)) {
    if (heads.length)
      lines.push(
        `Layer ${Number(layer) + 1}: ${heads.length === 1 ? 'head' : 'heads'} ${heads.map((head) => head + 1).join(', ')} ${heads.length === 1 ? 'is' : 'are'} switched off`,
      );
  }
  return lines;
}

/** Ablations that fit a model with this many layers and heads. */
export function fitTransformerAblations(
  ablations: TransformerAblations,
  spec: ArchitectureSpec,
): TransformerAblations {
  return {
    skip: ablations.skip.filter((layer) => layer < spec.layers),
    heads: Object.fromEntries(
      Object.entries(ablations.heads)
        .filter(([layer]) => Number(layer) < spec.layers)
        .map(([layer, heads]) => [layer, heads.filter((head) => head < spec.heads)] as const)
        .filter(([, heads]) => heads.length),
    ),
  };
}

/** Problems that would stop the edited settings from building a model. */
export function configProblems(config: ModelConfig): {
  spec: ArchitectureSpec | null;
  problems: string[];
} {
  let spec: ArchitectureSpec;
  try {
    spec = specFromConfig(config);
  } catch (error) {
    return { spec: null, problems: [error instanceof Error ? error.message : String(error)] };
  }
  const problems: string[] = [];
  if (spec.hiddenSize % spec.heads !== 0 && !('head_dim' in config)) {
    problems.push(
      `The width (${spec.hiddenSize}) must divide evenly by the number of heads (${spec.heads}).`,
    );
  }
  if (spec.kvHeads && spec.heads % spec.kvHeads !== 0) {
    problems.push(
      `The heads (${spec.heads}) must divide evenly by the key and value heads (${spec.kvHeads}).`,
    );
  }
  for (const [label, value] of [
    ['Layers', spec.layers],
    ['Heads', spec.heads],
    ['Width', spec.hiddenSize],
  ] as const) {
    if (!Number.isFinite(value) || value < 1) problems.push(`${label} must be at least 1.`);
  }
  return { spec, problems };
}

interface Props {
  config: ModelConfig;
  overrides: Record<string, unknown>;
  ablations: TransformerAblations;
  onOverrides(overrides: Record<string, unknown>): void;
  onAblations(ablations: TransformerAblations): void;
  onReset(): void;
}

/** A transformer's settings to change, and layers and heads to switch off. */
export function TransformerEdit({
  config,
  overrides,
  ablations,
  onOverrides,
  onAblations,
  onReset,
}: Props) {
  const edited = { ...config, ...overrides };
  const original = specFromConfig(config);
  const { spec, problems } = configProblems(edited);
  const shown = spec ?? original;
  const changes = describeConfigChanges(config, overrides);
  const ablationLines = describeTransformerAblations(ablations);
  const before = countParameters(original).total;
  const after = spec && !problems.length ? countParameters(spec).total : null;

  const set = (key: string, value: unknown) => {
    const next = { ...overrides };
    if (JSON.stringify(value) === JSON.stringify(config[key])) delete next[key];
    else next[key] = value;
    onOverrides(next);
  };

  const toggleSkip = (layer: number) =>
    onAblations({
      ...ablations,
      skip: ablations.skip.includes(layer)
        ? ablations.skip.filter((entry) => entry !== layer)
        : [...ablations.skip, layer],
    });

  const toggleHead = (layer: number, head: number) => {
    const current = ablations.heads[String(layer)] ?? [];
    const next = current.includes(head)
      ? current.filter((entry) => entry !== head)
      : [...current, head].sort((a, b) => a - b);
    const heads = { ...ablations.heads };
    if (next.length) heads[String(layer)] = next;
    else delete heads[String(layer)];
    onAblations({ ...ablations, heads });
  };

  return (
    <div className={styles.page}>
      <header className={styles.pageHeader}>
        <div>
          <h2>Edit and ablate</h2>
          <p className={styles.muted}>
            Change a setting to build a variant: the Structure, Pass and Code tabs follow. The
            checkpoint’s weights only fit its own shapes, so a changed model runs untrained.
            Ablations switch parts of the model off, on the trained checkpoint while no setting is
            changed.
          </p>
        </div>
        <button
          type="button"
          className={styles.toggle}
          disabled={!changes.length && !ablationLines.length}
          onClick={onReset}
        >
          <RotateCcw size={13} strokeWidth={1.8} />
          Back to the checkpoint
        </button>
      </header>

      <section className={styles.summary}>
        <dl className={styles.stats}>
          <div>
            <dt>Parameters</dt>
            <dd>
              {count(before)}
              {after !== null && after !== before ? ` → ${count(after)}` : ''}
            </dd>
          </div>
          <div>
            <dt>Weights</dt>
            <dd>{changes.length ? 'Untrained' : 'Trained checkpoint'}</dd>
          </div>
          <div>
            <dt>Ablations</dt>
            <dd>{ablationLines.length}</dd>
          </div>
        </dl>
        {problems.map((problem) => (
          <p key={problem} className={styles.error}>
            {problem}
          </p>
        ))}
        {changes.length || ablationLines.length ? (
          <ul className={styles.changes}>
            {changes.map((line) => (
              <li key={line}>{line}</li>
            ))}
            {ablationLines.map((line) => (
              <li key={line} data-ablation>
                {line}
              </li>
            ))}
          </ul>
        ) : null}
      </section>

      <table className={own.configTable}>
        <thead>
          <tr>
            <th scope="col">Setting</th>
            <th scope="col">Checkpoint</th>
            <th scope="col">This model</th>
          </tr>
        </thead>
        <tbody>
          {FIELDS.map((field) => {
            const key = fieldKey(config, field);
            if (!key) return null;
            const value = edited[key];
            const changed = key in overrides;
            return (
              <tr key={key}>
                <th scope="row">
                  <span className={changed ? own.changed : undefined}>{field.label}</span>{' '}
                  <code>{key}</code>
                </th>
                <td className={styles.mono}>{show(config[key], field.fallback)}</td>
                <td>
                  {field.kind === 'boolean' ? (
                    <input
                      type="checkbox"
                      aria-label={field.label}
                      checked={Boolean(value)}
                      onChange={(event) => set(key, event.target.checked)}
                    />
                  ) : field.kind === 'choice' ? (
                    <select
                      className={styles.selectField}
                      aria-label={field.label}
                      value={typeof value === 'string' ? value : ''}
                      onChange={(event) => set(key, event.target.value)}
                    >
                      {[
                        ...new Set([
                          ...(field.options ?? []),
                          ...(typeof value === 'string' ? [value] : []),
                        ]),
                      ].map((option) => (
                        <option key={option} value={option}>
                          {option}
                        </option>
                      ))}
                    </select>
                  ) : (
                    <input
                      type="number"
                      className={styles.numberField}
                      aria-label={field.label}
                      min={key === 'rope_theta' ? 1 : 1}
                      placeholder={field.fallback}
                      value={typeof value === 'number' ? value : ''}
                      onChange={(event) => {
                        const text = event.target.value;
                        if (text === '') set(key, config[key] ?? null);
                        else set(key, Math.max(1, Math.round(Number(text))));
                      }}
                    />
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>

      <h3 className={styles.layerHeading}>Layers and heads</h3>
      <p className={styles.muted} style={{ marginBottom: 12 }}>
        Skip a layer to pass its input straight through, or click heads to switch them off. Their
        outputs are set to zero before the attention output projection.
      </p>
      <div className={own.layerGrid}>
        {Array.from({ length: shown.layers }, (_, layer) => {
          const skipped = ablations.skip.includes(layer);
          const off = ablations.heads[String(layer)] ?? [];
          return (
            <div key={layer} className={own.layerCard} data-skipped={skipped || undefined}>
              <header>
                <span>Layer {layer + 1}</span>
                <label className={styles.check}>
                  <input type="checkbox" checked={skipped} onChange={() => toggleSkip(layer)} />
                  Skip
                </label>
              </header>
              <div className={own.heads} role="group" aria-label={`Heads of layer ${layer + 1}`}>
                {Array.from({ length: shown.heads }, (_, head) => (
                  <button
                    key={head}
                    type="button"
                    aria-pressed={off.includes(head)}
                    title={
                      off.includes(head)
                        ? `Switch head ${head + 1} back on`
                        : `Switch head ${head + 1} off`
                    }
                    onClick={() => toggleHead(layer, head)}
                  >
                    {head + 1}
                  </button>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
