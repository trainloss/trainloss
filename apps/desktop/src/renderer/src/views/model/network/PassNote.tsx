import type { NetworkDemo, NetworkSpec } from '@trainloss/models';
import type { ReactNode } from 'react';
import styles from '../SceneNote.module.css';
import { formatValue } from './colors';
import type { NetworkPlayer, PreparedResult } from './PassView';
import type { PassState } from './usePass';

const SHOWN_PREDICTIONS = 5;

interface Props {
  spec: NetworkSpec;
  demo: NetworkDemo;
  pass: PassState;
  player: NetworkPlayer;
  prepared: PreparedResult;
}

/**
 * Where the pass is, written in the 3D view above the part it is at. The numbers are in
 * the calculation beside the view; at the network's answer the note also shows how
 * likely each class is.
 */
export function NetworkPassNote({ spec, demo, pass, player, prepared }: Props): ReactNode {
  const { index, total, scope, depth, trail, plan } = player;
  const name = trail[trail.length - 1] ?? 'Network';
  const scopeStep = player.scopeStep;
  const done = pass.steps[scopeStep];
  const stepTitle = depth
    ? (player.built?.calc.steps[index]?.title ?? '')
    : (plan[index]?.title ?? 'The pass');

  if (!done) {
    return (
      <div className={styles.note}>
        <p className={styles.eyebrow}>
          {name} · Step {index + 1} of {total}
        </p>
        <h3 className={styles.title}>{stepTitle}</h3>
        {prepared.error || pass.error ? (
          <p className={styles.error}>{prepared.error ?? pass.error}</p>
        ) : (
          <p className={styles.hint}>
            {pass.running
              ? `Running step ${pass.steps.length + 1} of ${plan.length}…`
              : 'Waiting for an input.'}
          </p>
        )}
      </div>
    );
  }

  const hint =
    scope.kind === 'model'
      ? 'Click a layer, or a place on a map, to zoom in.'
      : scope.kind === 'layer'
        ? 'Click a place on a map, or an underlined number, to see its calculation.'
        : scope.kind === 'unit'
          ? 'Click another place on a map to follow that value instead.'
          : 'Click an underlined number to see its sum.';

  // At the network's answer, how likely each class is.
  const layer = spec.layers[done.layer];
  const dense = layer?.kind === 'dense' ? layer : null;
  const answer =
    scope.kind === 'model' &&
    scopeStep === plan.length - 1 &&
    dense &&
    !done.sequence &&
    dense.activation !== 'threshold';
  const output = done.output.data;
  const ranked = answer
    ? Array.from(output.keys())
        .sort((a, b) =>
          dense.activation === 'rbf' ? output[a]! - output[b]! : output[b]! - output[a]!,
        )
        .slice(0, SHOWN_PREDICTIONS)
    : null;

  return (
    <div className={styles.note} aria-live="polite">
      <p className={styles.eyebrow}>
        {name} · Step {index + 1} of {total}
        {done.skipped ? ' · skipped' : ''}
        {done.silenced.length ? ` · ${done.silenced.length} switched off` : ''}
      </p>
      <h3 className={styles.title}>{stepTitle}</h3>
      {ranked && dense ? (
        <div className={styles.figure}>
          <div className={styles.bars} role="group" aria-label="The network’s answer">
            {ranked.map((unit, at) => {
              const value = output[unit]!;
              const largest = Math.max(...ranked.map((entry) => Math.abs(output[entry]!)), 1e-9);
              const distance = dense.activation === 'rbf';
              const share = distance
                ? 1 - Math.abs(value) / (largest * 1.05)
                : Math.abs(value) / largest;
              return (
                <PredictionRow
                  key={unit}
                  label={demo.labels?.[unit] ?? `Unit ${unit + 1}`}
                  share={share}
                  value={
                    dense.activation === 'softmax'
                      ? `${(value * 100).toFixed(1)}%`
                      : distance
                        ? `distance ${formatValue(value)}`
                        : formatValue(value)
                  }
                  strong={at === 0}
                  onClick={() => {
                    player.zoomIn({ kind: 'layer', step: scopeStep });
                    player.zoomIn({
                      kind: 'unit',
                      step: scopeStep,
                      pick: { channel: unit, y: 0, x: 0 },
                    });
                  }}
                />
              );
            })}
          </div>
        </div>
      ) : null}
      <div className={styles.footer}>
        <p className={styles.hint}>
          {ranked ? 'Click a score to see how it is calculated.' : hint}
        </p>
      </div>
      {prepared.error ? <p className={styles.error}>{prepared.error}</p> : null}
      {pass.error ? <p className={styles.error}>{pass.error}</p> : null}
    </div>
  );
}

function PredictionRow({
  label,
  share,
  value,
  strong,
  onClick,
}: {
  label: string;
  share: number;
  value: string;
  strong: boolean;
  onClick(): void;
}) {
  return (
    <>
      <span className={styles.barLabel} data-strong={strong || undefined}>
        {label}
      </span>
      <span className={styles.bar}>
        <span style={{ width: `${Math.max(0, Math.min(1, share)) * 100}%` }} />
      </span>
      <button
        type="button"
        className={styles.chip}
        title="Show how this score is calculated"
        onClick={onClick}
      >
        <span className={styles.chipValue}>{value}</span>
      </button>
    </>
  );
}
