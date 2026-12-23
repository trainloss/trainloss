import type { ArchitectureSpec } from '@trainloss/models';
import { visibleText } from '@trainloss/viz';
import type { ReactNode } from 'react';
import { weightSize } from '@shared/model-files';
import { formatBytes } from '../describe';
import { percent } from '../inference';
import { InstallButton } from '../InstallButton';
import styles from '../SceneNote.module.css';
import { scopeName } from './scopes';
import type { TransformerPassState } from './TransformerPass';

const SHOWN_PREDICTIONS = 5;

/** What clicking in the 3D view does from the part shown. */
function zoomHint(pass: TransformerPassState): string | null {
  switch (pass.scope.kind) {
    case 'model':
      return 'Click a layer, the embedding or the output in the view to zoom into it.';
    case 'layer':
      return 'Click the heads, a norm ring or the MLP to zoom into it.';
    case 'attention':
      return 'Click a head to zoom into it.';
    case 'mlp':
      return 'Click a unit to zoom into it.';
    default:
      return null;
  }
}

/** What Run does before the first pass, and what it is busy with. */
function explain({ info, config, canRun, running, missing, download }: TransformerPassState) {
  if (!info) return 'Reading the model…';
  if (!canRun) return 'This model has no weights or tokenizer to run.';
  const size = formatBytes(weightSize(info.files));
  if (download) {
    const { received, bytes } = download;
    const amount = bytes ? `, ${formatBytes(received)} of ${formatBytes(bytes)}` : '';
    return `Downloading the model${amount}. The text runs once it is here.`;
  }
  if (running) return 'Running…';
  const changed = config ? ', with your changed settings and the checkpoint’s weights' : '';
  return `Press Run, or Enter in the text box, to ${
    missing
      ? `download the model (${size}) and send the text through it`
      : 'send the text through the model'
  }. It waits at the first step; step through with the arrows or press play. The model${
    missing ? '' : ` (${size} of weights)`
  } loads into memory while this view is open${changed}, and a text you have run before comes back at once.`;
}

/**
 * A short note in the 3D view over the part the pass is at: which step it is and, at the
 * end, the next-token probabilities. The calculation itself is on the right.
 */
export function TransformerPassNote({
  pass,
  spec,
}: {
  pass: TransformerPassState;
  spec: ArchitectureSpec;
}): ReactNode {
  const { trace, step } = pass;

  if (!trace || !step) {
    return (
      <div className={styles.note}>
        <p className={styles.eyebrow}>The tokens the model will read</p>
        <h3 className={styles.title}>Run the text through {spec.layers} layers</h3>
        <p className={styles.explain}>{explain(pass)}</p>
        {pass.error ? (
          <>
            <p className={styles.error}>{pass.error}</p>
            <div className={styles.actions}>
              <InstallButton
                packages={pass.missingPackages}
                onInstalled={() => void pass.start(pass.text)}
              />
            </div>
          </>
        ) : null}
      </div>
    );
  }

  const zoomed = pass.depth > 0;
  const title = zoomed
    ? (pass.built?.calc.steps[pass.index]?.title ?? scopeName(pass.scope, trace))
    : step.kind === 'layer'
      ? `Layer ${step.layer + 1}`
      : step.kind === 'embed'
        ? 'Embedding'
        : step.kind === 'tokens'
          ? 'Tokens'
          : 'Next token';
  const atOutput = !zoomed && step.kind === 'output';
  const next = (trace.next ?? []).slice(0, SHOWN_PREDICTIONS);
  const top = next[0]?.prob || 1;
  const hint = zoomHint(pass);
  // The calculation is written with the small model: a prediction opens that model's score
  // for the same token.
  const small = pass.small;
  const smallRank = (id: number) => {
    const smallId = small?.text.vocab.findIndex((entry) => entry.id === id) ?? -1;
    return small?.trace.next?.findIndex((entry) => entry.id === smallId) ?? -1;
  };

  return (
    <div className={styles.note} aria-live="polite">
      <p className={styles.eyebrow}>
        {zoomed ? `${scopeName(pass.scope, trace)} · ` : ''}Step {pass.index + 1} of {pass.total}
      </p>
      <h3 className={styles.title}>{title}</h3>
      {atOutput ? (
        <div className={styles.bars} role="group" aria-label="Most likely next tokens">
          {next.map((entry) => {
            const rank = smallRank(entry.id);
            return (
              <PredictionRow
                key={entry.id}
                label={visibleText(trace.texts.get(entry.id) ?? '')}
                share={entry.prob / top}
                value={percent(entry.prob)}
                onClick={rank >= 0 ? () => pass.zoomIn({ kind: 'logit', rank }) : null}
              />
            );
          })}
        </div>
      ) : null}
      {!zoomed && !atOutput && trace.lens && step.kind !== 'tokens' ? (
        <p className={styles.hint}>
          Over the layers: the token it would predict if it stopped there, and how sure it is.
        </p>
      ) : null}
      {hint && !atOutput ? <p className={styles.hint}>{hint}</p> : null}
      {pass.error ? <p className={styles.error}>{pass.error}</p> : null}
    </div>
  );
}

function PredictionRow({
  label,
  share,
  value,
  onClick,
}: {
  label: string;
  share: number;
  value: string;
  /** Opens the calculation of the score; null while it cannot be worked out. */
  onClick: (() => void) | null;
}) {
  return (
    <>
      <span className={styles.barLabel}>{label}</span>
      <span className={styles.bar}>
        <span style={{ width: `${Math.max(0, Math.min(1, share)) * 100}%` }} />
      </span>
      <button
        type="button"
        className={styles.chip}
        disabled={!onClick}
        onClick={onClick ?? undefined}
      >
        <span className={styles.chipValue}>{value}</span>
      </button>
    </>
  );
}
