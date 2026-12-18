import type { ArchitectureSpec } from '@trainloss/models';
import { visibleText, type ElementTarget } from '@trainloss/viz';
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { TransformerAblations } from '../../../state/model-edits';
import { CalcPanel } from '../calc/CalcPanel';
import { useKeepInView } from '../calc/keepInView';
import type { CalcLine } from '../calc/tex';
import { formatBytes } from '../describe';
import { lensAt, loadAttention, percent, type InferenceTrace } from '../inference';
import { InstallButton } from '../InstallButton';
import { absMax, cssColor, diverging, formatValue } from '../network/colors';
import { AttentionMatrix } from '../network/viz';
import styles from '../SceneNote.module.css';
import {
  embedCalc,
  layerCalc,
  outputCalc,
  streamSample,
  tokenCalc,
  type AttentionShares,
} from './step-calc';
import type { TransformerPassState } from './TransformerPass';

/** Tokens shown as chips; longer texts show their last ones. */
const SHOWN_TOKENS = 12;
const SHOWN_PREDICTIONS = 5;

/** Attention of every head in a layer, by trace and layer, fetched once each. */
const attentionCache = new Map<string, Promise<Float32Array[]>>();

function layerAttention(trace: InferenceTrace, layer: number): Promise<Float32Array[]> {
  const key = `${trace.id}:${layer}`;
  let pending = attentionCache.get(key);
  if (!pending) {
    if (attentionCache.size > 64) attentionCache.clear();
    pending = Promise.all(
      Array.from({ length: trace.headCount }, (_, head) => loadAttention(trace, layer, head)),
    );
    attentionCache.set(key, pending);
    pending.catch(() => attentionCache.delete(key));
  }
  return pending;
}

/** The shares one token gives every token: from one head, or the mean over the heads. */
function useShares(
  trace: InferenceTrace | null,
  layer: number | null,
  position: number | null,
  head: number | null,
): { attention: AttentionShares; matrix: Float32Array } | null {
  const [state, setState] = useState<{ key: string; maps: Float32Array[] } | null>(null);
  const key = trace && layer !== null ? `${trace.id}:${layer}` : null;
  useEffect(() => {
    if (!trace || layer === null || position === null || !key) return;
    let cancelled = false;
    layerAttention(trace, layer).then(
      (maps) => {
        if (!cancelled) setState({ key, maps });
      },
      () => undefined,
    );
    return () => {
      cancelled = true;
    };
  }, [trace, layer, position, key]);
  return useMemo(() => {
    if (!trace || position === null || !state || state.key !== key) return null;
    const count = trace.tokens.length;
    const rows =
      head !== null && state.maps[head] ? [state.maps[head]] : state.maps.filter(Boolean);
    if (!rows.length) return null;
    // Every token's shares, from the one head or averaged over all of them.
    const matrix = new Float32Array(count * count);
    for (const map of rows)
      for (let i = 0; i < matrix.length; i += 1) matrix[i]! += (map[i] ?? 0) / rows.length;
    const shares = trace.tokens.map((token, index) => ({
      text: token.text,
      share: matrix[position * count + index]!,
    }));
    return { attention: { shares, head: rows.length === 1 ? head : null }, matrix };
  }, [trace, position, state, key, head]);
}

/** The first numbers of a vector as small colored squares. */
function Strip({ values, scale }: { values: Float32Array | null; scale: number }) {
  if (!values) return null;
  return (
    <span className={styles.strip} aria-hidden="true">
      {Array.from(values, (value, index) => (
        <span key={index} style={{ background: cssColor(diverging(scale ? value / scale : 0)) }} />
      ))}
    </span>
  );
}

type Pick = { kind: 'token'; position: number } | { kind: 'prediction'; rank: number };

/**
 * What the pass is doing at its current step, written in the 3D view above that part of
 * the model. The text's tokens travel with it, each showing its vector as it is at this
 * point; a number opens its calculation beside the note.
 */
export function TransformerPassNote({
  pass,
  spec,
  ablations,
  selected,
}: {
  pass: TransformerPassState;
  spec: ArchitectureSpec;
  ablations: TransformerAblations;
  selected: ElementTarget | null;
}): ReactNode {
  const { trace, step, index, steps, info, config, running, canRun } = pass;
  const [pick, setPick] = useState<Pick | null>(null);
  const layer = step?.kind === 'layer' ? step.layer : null;
  const selectedHead =
    selected?.kind === 'head' && selected.layer === layer ? (selected.index ?? null) : null;
  const tokenPick = pick?.kind === 'token' ? pick.position : null;
  const attention = useShares(trace, layer, tokenPick, selectedHead);
  const root = useRef<HTMLDivElement>(null);
  useKeepInView(root, pick !== null);

  // A text with a different number of tokens leaves nothing to point at.
  const tokenCount = trace?.tokens.length ?? 0;
  const position = tokenPick !== null && tokenPick < tokenCount ? tokenPick : null;

  if (!trace || !step) {
    const weightBytes = info?.files
      .filter((file) => file.name.endsWith('.safetensors'))
      .reduce((sum, file) => sum + file.size, 0);
    return (
      <div className={styles.note}>
        <p className={styles.eyebrow}>The tokens the model will read</p>
        <h3 className={styles.title}>Run the text through {spec.layers} layers</h3>
        <p className={styles.explain}>
          {!canRun
            ? info
              ? 'This model has no weights or tokenizer to run.'
              : 'Reading the model…'
            : running
              ? 'Running…'
              : `Press Run, or Enter in the text box, to send the text through the model. It waits at the first step; step through with the arrows or press play. Running loads the model${weightBytes ? ` (${formatBytes(weightBytes)} of weights)` : ''} into memory${config ? ' with your changed settings, starting from the checkpoint’s weights' : ''}.`}
        </p>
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

  const count = trace.tokens.length;
  const first = Math.max(0, count - SHOWN_TOKENS);
  const positions = Array.from({ length: count - first }, (_, offset) => first + offset);
  const state =
    step.kind === 'tokens' || step.kind === 'embed'
      ? 0
      : step.kind === 'layer'
        ? step.layer + 1
        : trace.layerCount;
  const samples = positions.map((at) => streamSample(trace, state, at));
  const scale = absMax(samples.flatMap((values) => (values ? Array.from(values) : [])));
  const lens = trace.lens;
  const lensAtState = (at: number) => (lens ? (lensAt(trace, at)[state] ?? null) : null);

  let eyebrow = `Step ${index + 1} of ${steps.length}`;
  let title: string;
  let explain: string;
  let body: ReactNode;
  let calc: { title: string; subtitle: string; lines: CalcLine[]; extra?: ReactNode } | null = null;

  const chips = (value: (at: number) => ReactNode, sub?: (at: number) => ReactNode) => (
    <div className={styles.chips} role="group" aria-label="Tokens">
      {first > 0 ? <span className={styles.more}>+{first} earlier</span> : null}
      {positions.map((at, slot) => (
        <button
          key={at}
          type="button"
          className={styles.chip}
          aria-pressed={position === at}
          title="Show how this number is calculated"
          onClick={() => setPick(position === at ? null : { kind: 'token', position: at })}
        >
          <span className={styles.chipText}>{visibleText(trace.tokens[at]!.text)}</span>
          {step.kind === 'tokens' ? null : <Strip values={samples[slot]!} scale={scale} />}
          <span className={styles.chipValue}>{value(at)}</span>
          {sub ? <span className={styles.chipSub}>{sub(at)}</span> : null}
        </button>
      ))}
    </div>
  );

  if (step.kind === 'tokens') {
    title = 'Tokens';
    explain = `The tokenizer splits the text into ${count} pieces from its vocabulary. Each piece has an ID, and the IDs are all the model sees.`;
    body = chips((at) => `#${trace.tokens[at]!.id}`);
    if (position !== null)
      calc = {
        title: `Token ${position + 1}: ${visibleText(trace.tokens[position]!.text)}`,
        subtitle: 'From text to ID',
        lines: tokenCalc(trace, position, spec),
      };
  } else if (step.kind === 'embed') {
    title = 'Embedding';
    explain =
      'Each ID picks a row of the embedding table: a vector of numbers that stands for the token. The squares are its first numbers; below them, its length. These vectors are the stream every layer reads and adds to.';
    body = chips((at) => formatValue(trace.residualNorms[at]!));
    if (position !== null)
      calc = {
        title: `The vector for ${visibleText(trace.tokens[position]!.text)}`,
        subtitle: 'Embedding',
        lines: embedCalc(trace, position, spec),
      };
  } else if (step.kind === 'layer') {
    const skipped = ablations.skip.includes(step.layer);
    const off = ablations.heads[String(step.layer)] ?? [];
    title = `Layer ${step.layer + 1}`;
    explain = skipped
      ? 'This layer is skipped: the stream passes through unchanged.'
      : `Attention lets each token read the earlier ones through ${trace.headCount} heads, then a feed-forward network works on each token alone. Both add to the stream. Each token shows its vector after the layer, how far the layer moved it, and the token the model would predict from there.${off.length ? ` Heads ${off.map((head) => head + 1).join(', ')} are switched off.` : ''}`;
    body = chips(
      (at) => `+${formatValue(trace.updateNorms[step.layer * count + at]!)}`,
      lens
        ? (at) => {
            const row = lensAtState(at);
            return row && row.id !== null
              ? `→ ${visibleText(row.text ?? '')} ${percent(row.prob ?? 0)}`
              : '';
          }
        : undefined,
    );
    if (position !== null) {
      const labels = trace.tokens.map((token) => visibleText(token.text));
      calc = {
        title: `${visibleText(trace.tokens[position]!.text)} through layer ${step.layer + 1}`,
        subtitle: selectedHead !== null ? `Head ${selectedHead + 1} selected` : 'Layer',
        lines: layerCalc(trace, step.layer, position, spec, attention?.attention ?? null),
        extra: attention ? (
          <div className={styles.figure}>
            <p className={styles.hint}>
              {attention.attention.head === null
                ? `The shares each token takes of the others, averaged over the ${trace.headCount} heads. Select a head in the view to see its own.`
                : `The shares each token takes of the others in head ${attention.attention.head + 1}.`}{' '}
              Click a row to follow that token.
            </p>
            <AttentionMatrix
              values={attention.matrix}
              queries={labels}
              keys={labels}
              size={Math.min(300, count * 30)}
              selected={position}
              onPick={(query) => setPick({ kind: 'token', position: query })}
            />
          </div>
        ) : null,
      };
    }
  } else {
    const next = (trace.next ?? []).slice(0, SHOWN_PREDICTIONS);
    const top = next[0]?.prob || 1;
    title = 'Next token';
    explain =
      'The final norm and the output layer turn the last token’s vector into a score for every token in the vocabulary; a softmax turns the scores into probabilities.';
    const rank = pick?.kind === 'prediction' ? pick.rank : null;
    body = (
      <div className={styles.bars} role="group" aria-label="Most likely next tokens">
        {next.map((entry, at) => (
          <PredictionRow
            key={entry.id}
            label={visibleText(trace.texts.get(entry.id) ?? '')}
            share={entry.prob / top}
            value={percent(entry.prob)}
            pressed={rank === at}
            onClick={() => setPick(rank === at ? null : { kind: 'prediction', rank: at })}
          />
        ))}
      </div>
    );
    if (rank !== null && next[rank])
      calc = {
        title: `${visibleText(trace.texts.get(next[rank].id) ?? '')}: ${percent(next[rank].prob)}`,
        subtitle: 'From scores to probabilities',
        lines: outputCalc(trace, rank, spec),
      };
    eyebrow = `Step ${index + 1} of ${steps.length} · the prediction`;
  }

  return (
    <div ref={root} className={styles.note} aria-live="polite" data-calc={calc ? true : undefined}>
      <p className={styles.eyebrow}>{eyebrow}</p>
      <h3 className={styles.title}>{title}</h3>
      {calc ? null : <p className={styles.explain}>{explain}</p>}
      {body}
      <p className={styles.hint}>Click a number to see how it is calculated.</p>
      {pass.error ? <p className={styles.error}>{pass.error}</p> : null}
      {calc ? (
        <div className={styles.calc}>
          <CalcPanel
            title={calc.title}
            subtitle={calc.subtitle}
            lines={calc.lines}
            onClose={() => setPick(null)}
          >
            {calc.extra}
          </CalcPanel>
        </div>
      ) : null}
    </div>
  );
}

function PredictionRow({
  label,
  share,
  value,
  pressed,
  onClick,
}: {
  label: string;
  share: number;
  value: string;
  pressed: boolean;
  onClick(): void;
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
        aria-pressed={pressed}
        title="Show how this probability is calculated"
        onClick={onClick}
      >
        <span className={styles.chipValue}>{value}</span>
      </button>
    </>
  );
}
