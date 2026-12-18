import {
  countParameters,
  specFromConfig,
  type ArchitectureSpec,
  type ModelConfig,
} from '@trainloss/models';
import { ChevronDown, ChevronRight, RotateCcw } from 'lucide-react';
import { useState } from 'react';
import type { TransformerAblations } from '../../../state/model-edits';
import { NumberInput } from '../../../ui/NumberInput';
import { count } from '../describe';
import inspector from '../ModelEditor.module.css';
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

/** Upper limits that keep a typo from building a model the view cannot draw. */
const LIMITS: Record<string, number> = {
  num_hidden_layers: 256,
  n_layer: 256,
  num_layers: 256,
  num_attention_heads: 256,
  n_head: 256,
  encoder_attention_heads: 256,
  num_key_value_heads: 256,
  hidden_size: 16_384,
  n_embd: 16_384,
  d_model: 16_384,
};

interface Props {
  config: ModelConfig;
  overrides: Record<string, unknown>;
  ablations: TransformerAblations;
  onOverrides(overrides: Record<string, unknown>): void;
  onAblations(ablations: TransformerAblations): void;
  onReset(): void;
}

/**
 * A transformer's settings, each one editable: the 3D view rebuilds from them as they
 * change, and the pass and the exported code use them. Below them, layers and heads to
 * switch off.
 */
export function ArchitectureSettings({
  config,
  overrides,
  ablations,
  onOverrides,
  onAblations,
  onReset,
}: Props) {
  const [showAblations, setShowAblations] = useState(false);
  const edited = { ...config, ...overrides };
  const original = specFromConfig(config);
  const { spec, problems } = configProblems(edited);
  const shown = spec && !problems.length ? spec : original;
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

  const toggleSkip = (layer: number) => onAblations(toggledSkip(ablations, layer));

  const toggleHead = (layer: number, head: number) =>
    onAblations(toggledHead(ablations, layer, head));

  return (
    <section className={inspector.section} aria-label="Architecture">
      <div className={inspector.headingRow}>
        <h3 className={inspector.heading}>Architecture</h3>
        <button
          type="button"
          className={inspector.secondary}
          disabled={!changes.length && !ablationLines.length}
          title="Back to the checkpoint’s settings, with nothing switched off"
          onClick={onReset}
        >
          <RotateCcw size={13} strokeWidth={1.8} />
          Reset
        </button>
      </div>
      <div className={inspector.fields}>
        {FIELDS.map((field) => {
          const key = fieldKey(config, field);
          if (!key) return null;
          const value = edited[key];
          return (
            <label
              key={key}
              className={inspector.field}
              data-changed={key in overrides || undefined}
            >
              <span title={`${key}, ${show(config[key], field.fallback)} in the checkpoint`}>
                {field.label}
              </span>
              {field.kind === 'boolean' ? (
                <input
                  type="checkbox"
                  checked={Boolean(value)}
                  onChange={(event) => set(key, event.target.checked)}
                />
              ) : field.kind === 'choice' ? (
                <select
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
                <NumberInput
                  min={1}
                  max={LIMITS[key]}
                  placeholder={field.fallback}
                  value={typeof value === 'number' ? value : null}
                  onCommit={(next) => {
                    if (next === null) set(key, config[key] ?? null);
                    else set(key, Math.min(LIMITS[key] ?? Infinity, Math.max(1, Math.round(next))));
                  }}
                />
              )}
            </label>
          );
        })}
      </div>
      {problems.map((problem) => (
        <p key={problem} className={inspector.error}>
          {problem}
        </p>
      ))}
      <p className={inspector.note}>
        {changes.length
          ? `The changed model starts from the checkpoint’s trained weights. Added layers, heads and feed-forward units copy trained ones with their output at zero, so the model still predicts what the checkpoint does; a changed width keeps what fits and predicts differently. Parameters: ${count(before)} → ${after === null ? '—' : count(after)}.`
          : 'Change a value to rebuild the model. The pass and the exported code follow.'}
      </p>
      {changes.length || ablationLines.length ? (
        <ul className={inspector.changeList}>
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
      <button
        type="button"
        className={inspector.disclosure}
        aria-expanded={showAblations}
        onClick={() => setShowAblations((value) => !value)}
      >
        {showAblations ? (
          <ChevronDown size={13} strokeWidth={1.8} />
        ) : (
          <ChevronRight size={13} strokeWidth={1.8} />
        )}
        Switch off layers and heads
      </button>
      {showAblations ? (
        <>
          <p className={inspector.note}>
            A skipped layer passes its input straight through. A head switched off adds nothing: its
            output is set to zero before the attention output projection. You can also select a head
            in the view.
          </p>
          <div className={own.layerGrid}>
            {Array.from({ length: shown.layers }, (_, layer) => {
              const skipped = ablations.skip.includes(layer);
              const off = ablations.heads[String(layer)] ?? [];
              return (
                <div key={layer} className={own.layerCard} data-skipped={skipped || undefined}>
                  <header>
                    <span>Layer {layer + 1}</span>
                    <label className={own.skip}>
                      <input type="checkbox" checked={skipped} onChange={() => toggleSkip(layer)} />
                      Skip
                    </label>
                  </header>
                  <div
                    className={own.heads}
                    role="group"
                    aria-label={`Heads of layer ${layer + 1}`}
                  >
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
        </>
      ) : null}
    </section>
  );
}

/** The ablations with one head switched off, or back on. */
export function toggledHead(
  ablations: TransformerAblations,
  layer: number,
  head: number,
): TransformerAblations {
  const current = ablations.heads[String(layer)] ?? [];
  const next = current.includes(head)
    ? current.filter((entry) => entry !== head)
    : [...current, head].sort((a, b) => a - b);
  const heads = { ...ablations.heads };
  if (next.length) heads[String(layer)] = next;
  else delete heads[String(layer)];
  return { ...ablations, heads };
}

/** The ablations with one layer skipped, or back in. */
export function toggledSkip(ablations: TransformerAblations, layer: number): TransformerAblations {
  return {
    ...ablations,
    skip: ablations.skip.includes(layer)
      ? ablations.skip.filter((entry) => entry !== layer)
      : [...ablations.skip, layer],
  };
}
