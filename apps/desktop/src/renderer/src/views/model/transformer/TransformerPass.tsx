import type { ArchitectureSpec } from '@trainloss/models';
import { visibleText } from '@trainloss/viz';
import {
  ChevronDown,
  ChevronUp,
  Microscope,
  Pause,
  Play,
  PenLine,
  Repeat,
  Save,
  SkipBack,
  X,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage } from '../../../lib/bridge';
import { callEngine, missingPackagesOf } from '../../../state/engine';
import type { TransformerAblations } from '../../../state/model-edits';
import { notify } from '../../../state/notifications';
import { useSavedInputs } from '../../../state/saved-inputs';
import { IconButton } from '../../../ui/IconButton';
import { formatBytes } from '../describe';
import {
  lensAt,
  loadAttention,
  MAX_TRACE_TOKENS,
  percent,
  runTrace,
  type InferenceTrace,
} from '../inference';
import { InstallButton } from '../InstallButton';
import { absMax, formatValue } from '../network/colors';
import styles from '../network/Network.module.css';
import { AttentionMatrix, MapCanvas, ScaleKey, ScoreBars, VectorView } from '../network/viz';
import { engineSource } from '../weights';
import own from './Transformer.module.css';

export const PRESETS = [
  { name: 'Capital', text: 'The capital of France is' },
  { name: 'Counting', text: 'One, two, three, four,' },
  { name: 'Story', text: 'Once upon a time, there was a' },
  { name: 'Code', text: 'def add(a, b):\n    return' },
];

const SPEEDS = [0.5, 1, 2, 4] as const;
const BASE_DELAY = 1500;

type Step =
  { kind: 'tokens' } | { kind: 'embed' } | { kind: 'layer'; layer: number } | { kind: 'output' };

function stepTitle(step: Step): string {
  switch (step.kind) {
    case 'tokens':
      return 'Tokens';
    case 'embed':
      return 'Embedding';
    case 'layer':
      return `Layer ${step.layer + 1}`;
    case 'output':
      return 'Next token';
  }
}

interface RunState {
  trace: InferenceTrace | null;
  error: string | null;
  missingPackages: string[];
}

interface Props {
  info: ModelInfo | null;
  spec: ArchitectureSpec;
  /** Configuration values changed in the Edit tab; the model is then untrained. */
  config: Record<string, unknown> | null;
  ablations: TransformerAblations;
  onToggleHead(layer: number, head: number): void;
  /** The text in the input, kept by the editor so the Code tab can use it. */
  text: string;
  onText(text: string): void;
}

/** A sentence run through a transformer, shown one step at a time for as long as it plays. */
export function TransformerPass({
  info,
  spec,
  config,
  ablations,
  onToggleHead,
  text,
  onText: setText,
}: Props) {
  const [run, setRun] = useState<RunState>({ trace: null, error: null, missingPackages: [] });
  const [running, setRunning] = useState(false);
  const [current, setCurrent] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [loop, setLoop] = useState(true);
  const [writing, setWriting] = useState(false);
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]>(1);
  const [inside, setInside] = useState<{ open: boolean; head: number }>({ open: false, head: 0 });
  const [name, setName] = useState('');
  const items = useSavedInputs((state) => state.items);
  const saved = useMemo(() => items.filter((item) => item.family === 'lm-text'), [items]);
  const save = useSavedInputs((state) => state.save);
  const remove = useSavedInputs((state) => state.remove);
  const list = useRef<HTMLOListElement>(null);
  const lastText = useRef<string | null>(null);
  const loadedInfo = useRef<ModelInfo | null>(null);

  const settingsKey = JSON.stringify({ config, ablations });
  const canRun = Boolean(info && info.tensors.length && info.hasTokenizer);

  const start = useCallback(
    async (input: string) => {
      if (!info || !input.trim()) return null;
      loadedInfo.current = info;
      lastText.current = input;
      setRunning(true);
      try {
        const trace = await runTrace(info, input, { ablate: ablations, config });
        setRun({ trace, error: null, missingPackages: [] });
        return trace;
      } catch (error) {
        setRun({
          trace: null,
          error: errorMessage(error),
          missingPackages: missingPackagesOf(error),
        });
        return null;
      } finally {
        setRunning(false);
      }
    },
    // The settings key stands for the config and ablations.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [info, settingsKey],
  );

  // Edits and ablations rerun the last text.
  const ranWith = useRef(settingsKey);
  useEffect(() => {
    if (ranWith.current === settingsKey) return;
    ranWith.current = settingsKey;
    if (lastText.current) void start(lastText.current);
  }, [settingsKey, start]);

  // Closing the model frees it in the engine.
  useEffect(
    () => () => {
      const model = loadedInfo.current;
      const source = model ? engineSource(model) : null;
      if (source) void callEngine('inference.unload', { source }).catch(() => undefined);
    },
    [],
  );

  const trace = run.trace;
  const steps = useMemo((): Step[] => {
    if (!trace) return [];
    return [
      { kind: 'tokens' },
      { kind: 'embed' },
      ...Array.from({ length: trace.layerCount }, (_, layer): Step => ({ kind: 'layer', layer })),
      ...(trace.next ? [{ kind: 'output' } as Step] : []),
    ];
  }, [trace]);
  const last = Math.max(0, steps.length - 1);
  const index = Math.min(current, last);
  const step = steps[index];

  useEffect(() => {
    if (!playing || inside.open || !trace || running) return;
    const delay = BASE_DELAY / speed;
    const timer = setTimeout(
      () => {
        if (index < last) {
          setCurrent(index + 1);
          return;
        }
        if (!loop) {
          setPlaying(false);
          return;
        }
        const next = trace.next?.[0];
        if (writing && next && trace.tokens.length < MAX_TRACE_TOKENS) {
          // Keep writing: the predicted token joins the text and the pass runs again.
          const extended = `${lastText.current ?? text}${trace.texts.get(next.id) ?? ''}`;
          setText(extended);
          void start(extended).then(() => setCurrent(0));
          return;
        }
        setCurrent(0);
      },
      index === last ? delay * 1.8 : delay,
    );
    return () => clearTimeout(timer);
  }, [
    playing,
    inside.open,
    trace,
    running,
    index,
    last,
    speed,
    loop,
    writing,
    start,
    text,
    setText,
  ]);

  useEffect(() => {
    list.current?.querySelector('[aria-current="step"]')?.scrollIntoView({ block: 'nearest' });
  }, [index]);

  const go = (next: number) => {
    setCurrent(Math.max(0, Math.min(last, next)));
    setInside((state) => ({ ...state, open: false }));
  };

  const weightBytes = info?.files
    .filter((file) => file.name.endsWith('.safetensors'))
    .reduce((sum, file) => sum + file.size, 0);

  return (
    <div
      className={styles.pass}
      tabIndex={-1}
      onKeyDown={(event) => {
        if ((event.target as HTMLElement).closest('input, textarea, select')) return;
        if (event.key === 'ArrowDown') {
          event.preventDefault();
          setPlaying(false);
          go(index + 1);
        } else if (event.key === 'ArrowUp') {
          event.preventDefault();
          setPlaying(false);
          go(index - 1);
        } else if (event.key === ' ') {
          event.preventDefault();
          setPlaying((value) => !value);
        }
      }}
    >
      <aside className={styles.passSide}>
        <section className={styles.inputPanel} aria-label="Input">
          <header className={styles.panelHeader}>
            <h3>Input</h3>
            <p>
              Text the model reads, split into tokens. It predicts the token that comes next. Type
              your own or pick one.
            </p>
          </header>
          <div className={styles.presets} role="list" aria-label="Examples">
            {PRESETS.map((preset) => (
              <button
                key={preset.name}
                type="button"
                role="listitem"
                className={styles.preset}
                onClick={() => {
                  setText(preset.text);
                  void start(preset.text).then(() => {
                    setCurrent(0);
                    setPlaying(true);
                  });
                }}
              >
                <span>{preset.name}</span>
              </button>
            ))}
          </div>
          {saved.length ? (
            <div className={styles.presets} role="list" aria-label="Your inputs">
              {saved.map((item) => (
                <span key={item.id} role="listitem" className={styles.saved}>
                  <button
                    type="button"
                    className={styles.preset}
                    onClick={() => {
                      if (item.value.kind !== 'text') return;
                      setText(item.value.text);
                      void start(item.value.text).then(() => setCurrent(0));
                    }}
                  >
                    <span>{item.name}</span>
                  </button>
                  <IconButton
                    label={`Delete ${item.name}`}
                    size="sm"
                    onClick={() => remove(item.id)}
                  >
                    <X size={12} strokeWidth={2} />
                  </IconButton>
                </span>
              ))}
            </div>
          ) : null}
          <textarea
            className={own.text}
            value={text}
            rows={3}
            spellCheck={false}
            aria-label="Text"
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
                event.preventDefault();
                void start(text).then(() => setCurrent(0));
              }
            }}
          />
          <div className={styles.inputActions}>
            <button
              type="button"
              className={styles.primary}
              disabled={!canRun || running || !text.trim()}
              onClick={() =>
                void start(text).then(() => {
                  setCurrent(0);
                  setPlaying(true);
                })
              }
            >
              <Play size={13} strokeWidth={2} />
              {running ? 'Running…' : 'Run'}
            </button>
            <form
              className={styles.saveForm}
              onSubmit={(event) => {
                event.preventDefault();
                const label = name.trim();
                if (!label || !text.trim()) return;
                save('lm-text', label, { kind: 'text', text });
                setName('');
                notify(`Saved “${label}”`);
              }}
            >
              <input
                className={styles.textField}
                value={name}
                placeholder="Name this input"
                aria-label="Name for the saved input"
                onChange={(event) => setName(event.target.value)}
              />
              <IconButton label="Save this input" size="sm" type="submit" disabled={!name.trim()}>
                <Save size={14} strokeWidth={1.8} />
              </IconButton>
            </form>
          </div>
          {!canRun ? (
            <p className={styles.muted}>
              {info ? 'This model has no weights or tokenizer to run.' : 'Reading the model…'}
            </p>
          ) : !trace && !running ? (
            <p className={styles.muted}>
              Running loads the model
              {weightBytes ? ` (${formatBytes(weightBytes)} of weights)` : ''} into memory
              {config ? ' as an untrained copy with your edited settings' : ''}.
            </p>
          ) : null}
          {run.error ? (
            <div className={own.problem}>
              <p className={styles.muted}>{run.error}</p>
              <InstallButton packages={run.missingPackages} onInstalled={() => void start(text)} />
            </div>
          ) : null}
        </section>

        <div className={styles.player} role="toolbar" aria-label="Pass controls">
          <IconButton label="Back to the tokens" size="sm" disabled={!trace} onClick={() => go(0)}>
            <SkipBack size={14} strokeWidth={1.8} />
          </IconButton>
          <IconButton
            label="Previous step (Up arrow)"
            size="sm"
            disabled={!trace || index === 0}
            onClick={() => {
              setPlaying(false);
              go(index - 1);
            }}
          >
            <ChevronUp size={16} strokeWidth={1.8} />
          </IconButton>
          <button
            type="button"
            className={styles.playButton}
            disabled={!trace}
            aria-label={playing ? 'Pause (Space)' : 'Play (Space)'}
            title={playing ? 'Pause (Space)' : 'Play (Space)'}
            onClick={() => {
              if (!playing && index === last) setCurrent(0);
              setPlaying((value) => !value);
              setInside((state) => ({ ...state, open: false }));
            }}
          >
            {playing ? <Pause size={16} strokeWidth={2} /> : <Play size={16} strokeWidth={2} />}
          </button>
          <IconButton
            label="Next step (Down arrow)"
            size="sm"
            disabled={!trace || index === last}
            onClick={() => {
              setPlaying(false);
              go(index + 1);
            }}
          >
            <ChevronDown size={16} strokeWidth={1.8} />
          </IconButton>
          <IconButton
            label={loop ? 'Stop after one pass' : 'Keep looping'}
            size="sm"
            active={loop}
            onClick={() => setLoop((value) => !value)}
          >
            <Repeat size={14} strokeWidth={1.8} />
          </IconButton>
          {trace?.next ? (
            <IconButton
              label={
                writing ? 'Stop writing' : 'Keep writing: add the predicted token after each pass'
              }
              size="sm"
              active={writing}
              onClick={() => {
                setWriting((value) => !value);
                setLoop(true);
                setPlaying(true);
              }}
            >
              <PenLine size={14} strokeWidth={1.8} />
            </IconButton>
          ) : null}
          <label className={styles.speed}>
            <span className={styles.visuallyHidden}>Speed</span>
            <select
              value={speed}
              onChange={(event) => setSpeed(Number(event.target.value) as (typeof SPEEDS)[number])}
            >
              {SPEEDS.map((option) => (
                <option key={option} value={option}>
                  {option}×
                </option>
              ))}
            </select>
          </label>
          <span className={styles.counter}>{trace ? `${index + 1} / ${steps.length}` : ''}</span>
        </div>

        <ol ref={list} className={styles.steps} aria-label="Steps">
          {steps.map((entry, at) => (
            <li key={at}>
              <button
                type="button"
                className={styles.stepItem}
                aria-current={at === index ? 'step' : undefined}
                data-passed={at < index || undefined}
                data-playing={(playing && at === index) || undefined}
                onClick={() => {
                  setPlaying(false);
                  if (at === index) setInside((state) => ({ ...state, open: !state.open }));
                  else go(at);
                }}
              >
                <StepThumb trace={trace!} step={entry} />
                <span className={styles.stepText}>
                  <span className={styles.stepTitle}>{stepTitle(entry)}</span>
                  <span className={styles.stepShape}>{stepCaption(trace!, entry, ablations)}</span>
                </span>
              </button>
            </li>
          ))}
        </ol>
        {trace ? (
          <p className={styles.weightsNote}>
            {trace.untrained
              ? 'Untrained: the edited settings run with fresh random weights, so the predictions are noise until it is trained.'
              : `Trained weights from the checkpoint, run in ${trace.dtype} on ${trace.device}.`}{' '}
            The pass took {trace.elapsedMs.toLocaleString('en-US')} ms.
          </p>
        ) : null}
      </aside>

      <section className={styles.passMain} aria-live="polite">
        {!trace ? (
          <div className={own.empty}>
            <h3>Run a text to see it pass through {spec.layers} layers</h3>
            <p className={styles.muted}>
              Each step shows what one part of the model does to the text: the tokens it reads, the
              vectors they become, how every layer changes them, and the token it predicts next.
            </p>
          </div>
        ) : step && inside.open ? (
          <StepInsideView
            trace={trace}
            step={step}
            headDim={spec.headDim}
            head={inside.head}
            ablations={ablations}
            onHead={(head) => setInside({ open: true, head })}
            onToggleHead={onToggleHead}
            onBack={() => setInside((state) => ({ ...state, open: false }))}
          />
        ) : step ? (
          <StepOverview
            trace={trace}
            step={step}
            index={index}
            total={steps.length}
            ablations={ablations}
            onInside={(head) => {
              setPlaying(false);
              setInside({ open: true, head: head ?? 0 });
            }}
          />
        ) : null}
      </section>
    </div>
  );
}

function stepCaption(trace: InferenceTrace, step: Step, ablations: TransformerAblations): string {
  switch (step.kind) {
    case 'tokens':
      return `${trace.tokens.length} tokens${trace.truncated ? ', cut' : ''}`;
    case 'embed':
      return `${trace.tokens.length} vectors`;
    case 'layer': {
      if (ablations.skip.includes(step.layer)) return 'skipped';
      const off = ablations.heads[String(step.layer)]?.length ?? 0;
      return off ? `${off} heads off` : `${trace.headCount} heads`;
    }
    case 'output': {
      const top = trace.next?.[0];
      return top ? `${visibleText(trace.texts.get(top.id) ?? '')} · ${percent(top.prob)}` : '';
    }
  }
}

/** Per-position values for a step: how far it moved each token, or its size. */
function positionValues(trace: InferenceTrace, step: Step): Float32Array | null {
  const count = trace.tokens.length;
  if (step.kind === 'embed') return trace.residualNorms.subarray(0, count);
  if (step.kind === 'layer')
    return trace.updateNorms.subarray(step.layer * count, (step.layer + 1) * count);
  return null;
}

function StepThumb({ trace, step }: { trace: InferenceTrace; step: Step }) {
  const values = positionValues(trace, step);
  if (!values) return <span className={own.thumbIcon}>{step.kind === 'tokens' ? 'Aa' : '→'}</span>;
  return (
    <MapCanvas
      values={values}
      width={values.length}
      height={1}
      scale={absMax(values) || 1}
      size={40}
    />
  );
}

function tokenText(trace: InferenceTrace, id: number): string {
  return visibleText(trace.texts.get(id) ?? '');
}

/** Bars of one value per token, labeled with the tokens. */
function TokenBars({
  trace,
  values,
  label,
}: {
  trace: InferenceTrace;
  values: Float32Array;
  label: string;
}) {
  const scale = absMax(values) || 1;
  return (
    <div className={own.tokenBars} role="list" aria-label={label}>
      {trace.tokens.map((token, position) => (
        <div
          key={position}
          role="listitem"
          className={own.tokenBar}
          title={`${visibleText(token.text)}: ${formatValue(values[position]!)}`}
        >
          <span className={own.barTrack}>
            <span style={{ height: `${(values[position]! / scale) * 100}%` }} />
          </span>
          <span className={own.barValue}>{formatValue(values[position]!)}</span>
          <span className={own.barToken}>{visibleText(token.text)}</span>
        </div>
      ))}
    </div>
  );
}

function headMetrics(trace: InferenceTrace, layer: number) {
  const slice = (values: Float32Array) =>
    values.subarray(layer * trace.headCount, (layer + 1) * trace.headCount);
  return {
    spread: slice(trace.heads.spread),
    previous: slice(trace.heads.previous),
    first: slice(trace.heads.first),
  };
}

function StepOverview({
  trace,
  step,
  index,
  total,
  ablations,
  onInside,
}: {
  trace: InferenceTrace;
  step: Step;
  index: number;
  total: number;
  ablations: TransformerAblations;
  onInside(head?: number): void;
}) {
  const count = trace.tokens.length;
  let body: ReactNode;
  let explain: string;
  if (step.kind === 'tokens') {
    explain =
      'The tokenizer splits the text into pieces from its vocabulary. Each piece has an ID, and the IDs are all the model sees.';
    body = (
      <div className={own.tokenRow}>
        {trace.tokens.map((token, position) => (
          <span key={position} className={own.token}>
            <span>{visibleText(token.text)}</span>
            <span className={own.tokenId}>{token.id}</span>
          </span>
        ))}
      </div>
    );
  } else if (step.kind === 'embed') {
    explain =
      'Each ID picks a row of the embedding table: a vector that stands for the token. The bars show each vector’s length. These vectors are the residual stream that every layer reads and adds to.';
    body = (
      <TokenBars
        trace={trace}
        values={trace.residualNorms.subarray(0, count)}
        label="Vector length per token"
      />
    );
  } else if (step.kind === 'layer') {
    const skipped = ablations.skip.includes(step.layer);
    const off = ablations.heads[String(step.layer)] ?? [];
    explain = skipped
      ? 'This layer is skipped: the stream passes through unchanged.'
      : `Attention lets each token read the earlier ones through ${trace.headCount} heads, then a feed-forward network works on each token alone. Both add their result to the stream. The bars show how far this layer moved each token’s vector.${off.length ? ` Heads ${off.map((head) => head + 1).join(', ')} are switched off.` : ''}`;
    const metrics = headMetrics(trace, step.layer);
    const rows = trace.lens ? lensAt(trace, count - 1) : null;
    const before = rows?.[step.layer];
    const after = rows?.[step.layer + 1];
    const lastTop = trace.lens?.last[step.layer + 1] ?? null;
    body = (
      <>
        <TokenBars
          trace={trace}
          values={trace.updateNorms.subarray(step.layer * count, (step.layer + 1) * count)}
          label="How far the layer moved each token"
        />
        <section className={styles.subsection}>
          <h4>Attention heads</h4>
          <p className={styles.muted}>
            Spread is how evenly a head shares its attention (1 is even); the other two are the
            share it gives the previous token and the first token. Click a head to see its
            attention.
          </p>
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col">Head</th>
                <th scope="col">Spread</th>
                <th scope="col">Previous token</th>
                <th scope="col">First token</th>
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: trace.headCount }, (_, head) => (
                <tr
                  key={head}
                  className={own.headRow}
                  data-off={off.includes(head) || undefined}
                  onClick={() => onInside(head)}
                >
                  <td>
                    {head + 1}
                    {off.includes(head) ? ' (off)' : ''}
                  </td>
                  <td>
                    <Meter value={metrics.spread[head]!} text={metrics.spread[head]!.toFixed(2)} />
                  </td>
                  <td>
                    <Meter
                      value={metrics.previous[head]!}
                      text={percent(metrics.previous[head]!)}
                    />
                  </td>
                  <td>
                    <Meter value={metrics.first[head]!} text={percent(metrics.first[head]!)} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
        {before && after && lastTop ? (
          <section className={styles.prediction}>
            <h4>
              What the model would predict if it stopped here: “{visibleText(after.text ?? '')}” (
              {percent(after.prob ?? 0)})
            </h4>
            <p className={styles.muted}>
              The final norm and output layer applied to the stream after this layer, at the last
              token (a logit lens).
              {before.id !== after.id
                ? ` Before this layer it was “${visibleText(before.text ?? '')}”.`
                : ' Unchanged by this layer.'}
            </p>
            <ScoreBars
              items={lastTop.map((entry, rank) => ({
                label: tokenText(trace, entry.id),
                value: entry.prob,
                share: entry.prob / (lastTop[0]?.prob || 1),
                highlight: rank === 0,
              }))}
              format={percent}
            />
          </section>
        ) : null}
      </>
    );
  } else {
    explain =
      'The final norm and the output layer turn the last token’s vector into a score for every token in the vocabulary; softmax turns the scores into probabilities.';
    const next = trace.next ?? [];
    body = (
      <section className={styles.prediction}>
        <h4>
          Next token: “{tokenText(trace, next[0]?.id ?? 0)}” · {percent(next[0]?.prob ?? 0)}
        </h4>
        <ScoreBars
          items={next.map((entry, rank) => ({
            label: tokenText(trace, entry.id),
            value: entry.prob,
            share: entry.prob / (next[0]?.prob || 1),
            highlight: rank === 0,
          }))}
          format={percent}
        />
      </section>
    );
  }
  return (
    <article className={styles.step} key={`${trace.id}-${index}`}>
      <header className={styles.stepHeader}>
        <div>
          <p className={styles.eyebrow}>
            Step {index + 1} of {total}
          </p>
          <h3>{stepTitle(step)}</h3>
        </div>
        <div className={styles.stepActions}>
          <button type="button" className={styles.primary} onClick={() => onInside()}>
            <Microscope size={14} strokeWidth={1.8} />
            Inside this step
          </button>
        </div>
      </header>
      <p className={styles.explain}>{explain}</p>
      {body}
    </article>
  );
}

function Meter({ value, text }: { value: number; text: string }) {
  return (
    <span className={own.meter}>
      <span className={own.meterTrack}>
        <span style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
      </span>
      {text}
    </span>
  );
}

function StepInsideView({
  trace,
  step,
  headDim,
  head,
  ablations,
  onHead,
  onToggleHead,
  onBack,
}: {
  trace: InferenceTrace;
  step: Step;
  headDim: number;
  head: number;
  ablations: TransformerAblations;
  onHead(head: number): void;
  onToggleHead(layer: number, head: number): void;
  onBack(): void;
}) {
  const count = trace.tokens.length;
  const layer = step.kind === 'layer' ? step.layer : null;
  const [maps, setMaps] = useState<{ key: string; values: Float32Array[] } | null>(null);
  const [failure, setFailure] = useState<{ key: string; message: string } | null>(null);
  const [query, setQuery] = useState(count - 1);
  const key = layer === null ? null : `${trace.id}:${layer}`;

  useEffect(() => {
    if (layer === null || !key) return;
    let cancelled = false;
    Promise.all(
      Array.from({ length: trace.headCount }, (_, index) => loadAttention(trace, layer, index)),
    ).then(
      (values) => {
        if (!cancelled) setMaps({ key, values });
      },
      (reason: unknown) => {
        if (!cancelled) setFailure({ key, message: errorMessage(reason) });
      },
    );
    return () => {
      cancelled = true;
    };
    // The key covers the trace and the layer.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const labels = trace.tokens.map((token) => visibleText(token.text));
  const error = failure && failure.key === key ? failure.message : null;
  let body: ReactNode = null;
  if (step.kind === 'tokens') {
    body = (
      <table className={styles.table}>
        <thead>
          <tr>
            <th scope="col">Position</th>
            <th scope="col">Token</th>
            <th scope="col">ID</th>
            <th scope="col">UTF-8 bytes</th>
          </tr>
        </thead>
        <tbody>
          {trace.tokens.map((token, position) => (
            <tr key={position}>
              <td>{position + 1}</td>
              <td>{visibleText(token.text)}</td>
              <td>{token.id}</td>
              <td>
                {Array.from(new TextEncoder().encode(token.text), (byte) =>
                  byte.toString(16).padStart(2, '0'),
                ).join(' ')}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    );
  } else if (step.kind === 'embed' || step.kind === 'output') {
    const rows = trace.lens ? trace.tokens.map((_, position) => lensAt(trace, position)) : null;
    const state = step.kind === 'embed' ? 0 : trace.layerCount;
    body = (
      <>
        <p className={styles.explain}>
          {step.kind === 'embed'
            ? 'Each token’s vector length, and the token the output layer would pick from the embedding alone, before any layer has run.'
            : 'At every position the model predicts the token after it. The last row is the prediction for the text’s next token.'}
        </p>
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">Token</th>
              <th scope="col">Vector length</th>
              {rows ? <th scope="col">Predicts next</th> : null}
              {rows ? <th scope="col">Probability</th> : null}
            </tr>
          </thead>
          <tbody>
            {trace.tokens.map((token, position) => {
              const row = rows?.[position]?.[state];
              return (
                <tr key={position}>
                  <td>{visibleText(token.text)}</td>
                  <td>{formatValue(trace.residualNorms[state * count + position]!)}</td>
                  {row ? <td>{visibleText(row.text ?? '')}</td> : null}
                  {row ? <td>{percent(row.prob ?? 0)}</td> : null}
                </tr>
              );
            })}
          </tbody>
        </table>
        {step.kind === 'output' && trace.lens ? (
          <section className={styles.subsection}>
            <h4>How the prediction formed, layer by layer</h4>
            <p className={styles.muted}>The top token at the last position after each layer.</p>
            <ol className={own.lensTrail}>
              {lensAt(trace, count - 1).map((row) => (
                <li key={row.state}>
                  <span className={styles.muted}>
                    {row.state === 0 ? 'Embedding' : `Layer ${row.state}`}
                  </span>
                  <span>{visibleText(row.text ?? '')}</span>
                  <Meter value={row.prob ?? 0} text={percent(row.prob ?? 0)} />
                </li>
              ))}
            </ol>
          </section>
        ) : null}
      </>
    );
  } else if (layer !== null) {
    const values = maps?.key === key ? maps.values : null;
    const off = ablations.heads[String(layer)] ?? [];
    const before = trace.residualNorms.subarray(layer * count, (layer + 1) * count);
    const after = trace.residualNorms.subarray((layer + 1) * count, (layer + 2) * count);
    const update = trace.updateNorms.subarray(layer * count, (layer + 1) * count);
    const selected = values?.[head];
    body = (
      <>
        <p className={styles.explain}>
          The stream after this layer is x + attention(norm(x)) + feed-forward(norm(…)). Each head
          scores every earlier token with a dot product of query and key divided by √{headDim},
          turns the scores into shares with a softmax, and adds up the value vectors in those
          shares. Click a head to look closer, or a row to follow one token.
        </p>
        {error ? <p className={styles.error}>{error}</p> : null}
        {!values && !error ? <p className={styles.muted}>Reading the attention weights…</p> : null}
        {values ? (
          <div className={own.headGrid}>
            {values.map((matrix, index) => (
              <button
                key={index}
                type="button"
                className={own.headTile}
                aria-pressed={index === head}
                data-off={off.includes(index) || undefined}
                onClick={() => onHead(index)}
              >
                <MapCanvas values={matrix} width={count} height={count} scale={1} size={96} />
                <span>
                  Head {index + 1}
                  {off.includes(index) ? ' · off' : ''}
                </span>
              </button>
            ))}
          </div>
        ) : null}
        {selected ? (
          <section className={styles.subsection}>
            <div className={styles.subHeader}>
              <h4>Head {head + 1}</h4>
              <button
                type="button"
                className={styles.toggle}
                aria-pressed={off.includes(head)}
                onClick={() => onToggleHead(layer, head)}
              >
                {off.includes(head) ? 'Switch this head back on' : 'Switch this head off'}
              </button>
            </div>
            <div className={styles.insideRow}>
              <AttentionMatrix
                values={selected}
                queries={labels}
                keys={labels}
                size={Math.min(420, count * 34)}
                selected={query}
                onPick={setQuery}
              />
              <div className={styles.equations}>
                <p className={styles.muted}>
                  “{labels[query]}” takes these shares of each token’s value:
                </p>
                {labels.map((label, index) => {
                  const share = selected[query * count + index]!;
                  if (index > query && trace.next) return null;
                  return (
                    <div
                      key={index}
                      className={styles.equation}
                      data-strong={
                        share ===
                          Math.max(...selected.subarray(query * count, (query + 1) * count)) ||
                        undefined
                      }
                    >
                      <span>{label}</span>
                      <span>{percent(share)}</span>
                    </div>
                  );
                })}
              </div>
            </div>
            <ScaleKey scale={1} label="Share" positive />
          </section>
        ) : null}
        <section className={styles.subsection}>
          <h4>The stream before and after</h4>
          <table className={styles.table}>
            <thead>
              <tr>
                <th scope="col">Token</th>
                <th scope="col">Length before</th>
                <th scope="col">Change added</th>
                <th scope="col">Length after</th>
              </tr>
            </thead>
            <tbody>
              {labels.map((label, position) => (
                <tr key={position}>
                  <td>{label}</td>
                  <td>{formatValue(before[position]!)}</td>
                  <td>{formatValue(update[position]!)}</td>
                  <td>{formatValue(after[position]!)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <VectorView values={update} labels={labels} />
        </section>
      </>
    );
  }
  return (
    <article className={styles.step}>
      <header className={styles.stepHeader}>
        <div>
          <p className={styles.eyebrow}>Inside {stepTitle(step)}</p>
          <h3>How the numbers are made</h3>
        </div>
        <button type="button" className={styles.toggle} onClick={onBack}>
          Back to the step
        </button>
      </header>
      {body}
    </article>
  );
}
