import { visibleText } from '@trainloss/viz';
import { Microscope, PenLine, Play, Save, Trash2, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage } from '../../../lib/bridge';
import { callEngine, missingPackagesOf } from '../../../state/engine';
import type { TransformerAblations } from '../../../state/model-edits';
import { notify } from '../../../state/notifications';
import { useSavedInputs } from '../../../state/saved-inputs';
import { IconButton } from '../../../ui/IconButton';
import { passKeys, PassLayout, Transport, type Speed } from '../CanvasOverlay';
import overlay from '../CanvasOverlay.module.css';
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
import { type Step } from './pass-view';
import own from './Transformer.module.css';

export const PRESETS = [
  { name: 'Capital', text: 'The capital of France is' },
  { name: 'Counting', text: 'One, two, three, four,' },
  { name: 'Story', text: 'Once upon a time, there was a' },
  { name: 'Code', text: 'def add(a, b):\n    return' },
];

const BASE_DELAY = 1500;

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

interface Options {
  info: ModelInfo | null;
  /** Configuration values changed in the model panel; the model is then untrained. */
  config: Record<string, unknown> | null;
  ablations: TransformerAblations;
  /** The text in the input, shared with the tokenizer and the exported code. */
  text: string;
  setText(text: string): void;
  /** False while the view shows something else: playback and keys pause. */
  active: boolean;
}

/** A text run through a transformer, played one step at a time for as long as it plays. */
export function useTransformerPass({ info, config, ablations, text, setText, active }: Options) {
  const [run, setRun] = useState<RunState>({ trace: null, error: null, missingPackages: [] });
  const [running, setRunning] = useState(false);
  const [current, setCurrent] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [loop, setLoop] = useState(true);
  const [writing, setWriting] = useState(false);
  const [speed, setSpeed] = useState<Speed>(1);
  const [inside, setInside] = useState<{ open: boolean; head: number }>({ open: false, head: 0 });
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
    if (!active || !playing || inside.open || !trace || running) return;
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
    active,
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

  const go = (next: number) => {
    setCurrent(Math.max(0, Math.min(last, next)));
    setInside((state) => ({ ...state, open: false }));
  };
  const stepBy = (delta: number) => {
    setPlaying(false);
    go(index + delta);
  };
  const togglePlay = () => {
    if (!playing && index === last) setCurrent(0);
    setPlaying((value) => !value);
    setInside((state) => ({ ...state, open: false }));
  };
  /** Runs a text and plays it from the first step. */
  const play = (input: string) =>
    void start(input).then((result) => {
      if (!result) return;
      setCurrent(0);
      setPlaying(true);
    });

  const keys = useRef({ stepBy, togglePlay, ready: Boolean(trace) });
  useEffect(() => {
    keys.current = { stepBy, togglePlay, ready: Boolean(trace) };
  });
  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (!keys.current.ready) return;
      passKeys(event, {
        previous: () => keys.current.stepBy(-1),
        next: () => keys.current.stepBy(1),
        toggle: () => keys.current.togglePlay(),
      });
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [active]);

  return {
    info,
    config,
    text,
    setText,
    trace,
    error: run.error,
    missingPackages: run.missingPackages,
    running,
    canRun,
    steps,
    index,
    step,
    last,
    playing,
    loop,
    setLoop,
    writing,
    setWriting,
    speed,
    setSpeed,
    inside,
    setInside,
    setPlaying,
    go,
    stepBy,
    togglePlay,
    play,
    start,
  };
}

export type TransformerPassState = ReturnType<typeof useTransformerPass>;

/** The input, the run button and the playback controls, along the top of the view. */
function PassBar({ pass }: { pass: TransformerPassState }) {
  const { text, setText, trace, running, canRun } = pass;
  const items = useSavedInputs((state) => state.items);
  const saved = useMemo(() => items.filter((item) => item.family === 'lm-text'), [items]);
  const save = useSavedInputs((state) => state.save);
  const remove = useSavedInputs((state) => state.remove);
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState('');
  const savedHere = saved.find((item) => item.value.kind === 'text' && item.value.text === text);

  return (
    <div className={overlay.bar}>
      <textarea
        className={own.barText}
        value={text}
        rows={text.includes('\n') ? 2 : 1}
        spellCheck={false}
        aria-label="Text to run"
        placeholder="Type a text for the model to read"
        onChange={(event) => setText(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            if (canRun && !running && text.trim()) pass.play(text);
          }
        }}
      />
      <select
        className={own.barSelect}
        aria-label="Example texts"
        value=""
        onChange={(event) => {
          const value = event.target.value;
          if (!value) return;
          setText(value);
          if (canRun) pass.play(value);
        }}
      >
        <option value="">Examples</option>
        {PRESETS.map((preset) => (
          <option key={preset.name} value={preset.text}>
            {preset.name}
          </option>
        ))}
        {saved.length ? (
          <optgroup label="Your inputs">
            {saved.map((item) =>
              item.value.kind === 'text' ? (
                <option key={item.id} value={item.value.text}>
                  {item.name}
                </option>
              ) : null,
            )}
          </optgroup>
        ) : null}
      </select>
      {naming ? (
        <form
          className={own.barSave}
          onSubmit={(event) => {
            event.preventDefault();
            const label = name.trim();
            if (!label || !text.trim()) return;
            save('lm-text', label, { kind: 'text', text });
            notify(`Saved “${label}”`);
            setName('');
            setNaming(false);
          }}
        >
          <input
            className={styles.textField}
            value={name}
            placeholder="Name"
            aria-label="Name for the saved input"
            autoFocus
            onChange={(event) => setName(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Escape') setNaming(false);
            }}
          />
          <IconButton label="Save" size="sm" type="submit" disabled={!name.trim()}>
            <Save size={14} strokeWidth={1.8} />
          </IconButton>
          <IconButton label="Cancel" size="sm" onClick={() => setNaming(false)}>
            <X size={13} strokeWidth={1.8} />
          </IconButton>
        </form>
      ) : savedHere ? (
        <IconButton
          label={`Delete the saved input “${savedHere.name}”`}
          size="sm"
          onClick={() => remove(savedHere.id)}
        >
          <Trash2 size={14} strokeWidth={1.8} />
        </IconButton>
      ) : (
        <IconButton
          label="Save this input"
          size="sm"
          disabled={!text.trim()}
          onClick={() => setNaming(true)}
        >
          <Save size={14} strokeWidth={1.8} />
        </IconButton>
      )}
      <button
        type="button"
        className={styles.primary}
        disabled={!canRun || running || !text.trim()}
        title="Run the text through the model (Enter)"
        onClick={() => pass.play(text)}
      >
        <Play size={13} strokeWidth={2} />
        {running ? 'Running…' : 'Run'}
      </button>
      <span className={own.barSeparator} aria-hidden="true" />
      <Transport
        playing={pass.playing}
        ready={Boolean(trace)}
        index={pass.index}
        total={pass.steps.length}
        canNext={pass.index < pass.last}
        loop={pass.loop}
        speed={pass.speed}
        onPlay={pass.togglePlay}
        onGo={(next) => {
          pass.setPlaying(false);
          pass.go(next);
        }}
        onLoop={() => pass.setLoop(!pass.loop)}
        onSpeed={pass.setSpeed}
      >
        {trace?.next ? (
          <IconButton
            label={
              pass.writing
                ? 'Stop writing'
                : 'Keep writing: add the predicted token after each pass'
            }
            size="sm"
            active={pass.writing}
            onClick={() => {
              pass.setWriting(!pass.writing);
              pass.setLoop(true);
              pass.setPlaying(true);
            }}
          >
            <PenLine size={14} strokeWidth={1.8} />
          </IconButton>
        ) : null}
      </Transport>
    </div>
  );
}

/** The steps of the pass, down the left side. */
function StepRail({
  pass,
  ablations,
}: {
  pass: TransformerPassState;
  ablations: TransformerAblations;
}) {
  const { trace, steps, index, playing } = pass;
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    list.current?.querySelector('[aria-current="step"]')?.scrollIntoView({ block: 'nearest' });
  }, [index]);
  if (!trace) return null;
  return (
    <div className={`${overlay.card} ${own.rail}`}>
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
                pass.setPlaying(false);
                if (at === index) pass.setInside({ ...pass.inside, open: !pass.inside.open });
                else pass.go(at);
              }}
            >
              <StepThumb trace={trace} step={entry} />
              <span className={styles.stepText}>
                <span className={styles.stepTitle}>{stepTitle(entry)}</span>
                <span className={styles.stepShape}>{stepCaption(trace, entry, ablations)}</span>
              </span>
            </button>
          </li>
        ))}
      </ol>
      <p className={styles.weightsNote}>
        {trace.untrained
          ? 'Untrained: the edited settings run with fresh random weights, so the predictions are noise until it is trained.'
          : `Trained weights, run in ${trace.dtype} on ${trace.device}.`}{' '}
        The pass took {trace.elapsedMs.toLocaleString('en-US')} ms.
      </p>
    </div>
  );
}

/** The step the pass is at, or a closer look inside it, down the right side. */
function StepPanel({
  pass,
  layers,
  headDim,
  ablations,
  onToggleHead,
}: {
  pass: TransformerPassState;
  layers: number;
  headDim: number;
  ablations: TransformerAblations;
  onToggleHead(layer: number, head: number): void;
}) {
  const { trace, step, index, steps, inside, info, config, running, canRun } = pass;
  const weightBytes = info?.files
    .filter((file) => file.name.endsWith('.safetensors'))
    .reduce((sum, file) => sum + file.size, 0);
  return (
    <div className={`${overlay.card} ${own.panel}`} aria-live="polite">
      {!trace ? (
        <div className={own.empty}>
          <h3>Run a text through {layers} layers</h3>
          <p className={styles.muted}>
            The tokens appear where the model reads them. Run the text to follow it through the
            model one step at a time: the embedding, every layer, and the token it predicts next.
          </p>
          {!canRun ? (
            <p className={styles.muted}>
              {info ? 'This model has no weights or tokenizer to run.' : 'Reading the model…'}
            </p>
          ) : running ? (
            <p className={styles.muted}>Running…</p>
          ) : (
            <p className={styles.muted}>
              Running loads the model
              {weightBytes ? ` (${formatBytes(weightBytes)} of weights)` : ''} into memory
              {config ? ' as an untrained copy with your edited settings' : ''}.
            </p>
          )}
          {pass.error ? (
            <div className={own.problem}>
              <p className={styles.error}>{pass.error}</p>
              <InstallButton
                packages={pass.missingPackages}
                onInstalled={() => void pass.start(pass.text)}
              />
            </div>
          ) : null}
        </div>
      ) : step && inside.open ? (
        <StepInsideView
          trace={trace}
          step={step}
          headDim={headDim}
          head={inside.head}
          ablations={ablations}
          onHead={(head) => pass.setInside({ open: true, head })}
          onToggleHead={onToggleHead}
          onBack={() => pass.setInside({ ...inside, open: false })}
        />
      ) : step ? (
        <StepOverview
          trace={trace}
          step={step}
          index={index}
          total={steps.length}
          ablations={ablations}
          onInside={(head) => {
            pass.setPlaying(false);
            pass.setInside({ open: true, head: head ?? 0 });
          }}
        />
      ) : null}
      {pass.error && trace ? <p className={styles.error}>{pass.error}</p> : null}
    </div>
  );
}

/** The pass drawn over the 3D view: input and controls on top, steps left, the step right. */
export function TransformerPassOverlay({
  pass,
  layers,
  headDim,
  ablations,
  onToggleHead,
}: {
  pass: TransformerPassState;
  layers: number;
  headDim: number;
  ablations: TransformerAblations;
  onToggleHead(layer: number, head: number): void;
}): ReactNode {
  return (
    <PassLayout
      wide={pass.inside.open}
      leftWidth={210}
      top={<PassBar pass={pass} />}
      left={<StepRail pass={pass} ablations={ablations} />}
      right={
        <StepPanel
          pass={pass}
          layers={layers}
          headDim={headDim}
          ablations={ablations}
          onToggleHead={onToggleHead}
        />
      }
    />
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
