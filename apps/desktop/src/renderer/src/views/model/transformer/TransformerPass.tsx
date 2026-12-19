import type { ArchitectureSpec } from '@trainloss/models';
import {
  mlpPointsPerLayer as pointsPerLayer,
  visibleText,
  type ElementTarget,
  type PartFocus,
} from '@trainloss/viz';
import { PenLine, Play, Save, Trash2, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage } from '../../../lib/bridge';
import { callEngine, missingPackagesOf } from '../../../state/engine';
import type { TransformerAblations } from '../../../state/model-edits';
import { notify } from '../../../state/notifications';
import { useSavedInputs } from '../../../state/saved-inputs';
import { IconButton } from '../../../ui/IconButton';
import { CalcCard, PlainCalcView, ZoomTrail } from '../calc/PlainCalc';
import { passKeys, PassLayout, Transport, type Speed } from '../CanvasOverlay';
import overlay from '../CanvasOverlay.module.css';
import {
  MAX_TRACE_TOKENS,
  percent,
  preloadModel,
  runTrace,
  type InferenceTrace,
} from '../inference';
import styles from '../network/Network.module.css';
import { engineSource } from '../weights';
import { buildScope } from './calc';
import { useNeeds, type NormRole } from './detail';
import { type Step } from './pass-view';
import {
  clickedScope,
  MODEL,
  scopeKeep,
  scopeName,
  scopeNeeds,
  tokenName,
  type Scope,
} from './scopes';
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
  /** The text the trace ran. */
  text: string;
  error: string | null;
  missingPackages: string[];
}

/** A part zoomed into, and the step of its own calculation the view is at. */
interface Zoomed {
  scope: Scope;
  index: number;
}

interface Options {
  info: ModelInfo | null;
  spec: ArchitectureSpec | null;
  /** Configuration values changed in the model panel, run from the checkpoint's weights. */
  config: Record<string, unknown> | null;
  ablations: TransformerAblations;
  /** The text in the input, shared with the tokenizer and the exported code. */
  text: string;
  setText(text: string): void;
  /** False while the view shows something else: playback and keys pause. */
  active: boolean;
}

/** A text run through a transformer, played one step at a time for as long as it plays. */
export function useTransformerPass({
  info,
  spec,
  config,
  ablations,
  text,
  setText,
  active,
}: Options) {
  const [run, setRun] = useState<RunState>({
    trace: null,
    text: '',
    error: null,
    missingPackages: [],
  });
  const [running, setRunning] = useState(false);
  const [current, setCurrent] = useState(0);
  // A pass waits at its first step until the reader plays it or steps through it.
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(false);
  const [writing, setWriting] = useState(false);
  const [speed, setSpeed] = useState<Speed>(1);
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
        setRun({ trace, text: input, error: null, missingPackages: [] });
        return trace;
      } catch (error) {
        setRun({
          trace: null,
          text: input,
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

  // Opening the pass loads the model in the background, so Run only runs the text.
  useEffect(() => {
    if (!active || !info || !canRun) return;
    loadedInfo.current = info;
    preloadModel(info, config);
    // The settings key stands for the config.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, info, canRun, settingsKey]);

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
  const modelLast = Math.max(0, steps.length - 1);
  const modelIndex = Math.min(current, modelLast);
  const step = steps[modelIndex];

  // Zooming in: a stack of parts, each with its own steps. Empty is the whole model.
  const [zoomState, setZoomState] = useState<{ traceId: number | null; stack: Zoomed[] }>({
    traceId: null,
    stack: [],
  });
  // A new run starts from the whole model.
  const stack = zoomState.traceId === (trace?.id ?? null) ? zoomState.stack : [];
  const setStack = (update: (stack: Zoomed[]) => Zoomed[]) =>
    setZoomState((state) => ({
      traceId: trace?.id ?? null,
      stack: update(state.traceId === (trace?.id ?? null) ? state.stack : []),
    }));
  const top = stack[stack.length - 1] ?? null;
  const scope: Scope = top?.scope ?? MODEL;

  // The token whose numbers the calculations follow; the last one unless picked.
  const [picked, setPicked] = useState<number | null>(null);
  const tokenCount = trace?.tokens.length ?? 0;
  const position = picked !== null && picked < tokenCount ? picked : Math.max(0, tokenCount - 1);

  const intermediate = spec?.intermediateSize ?? 1;
  const gated = spec?.mlp === 'gated';
  const needs = useMemo(
    () =>
      trace
        ? scopeNeeds(scope, position, trace, top ? null : modelIndex, { intermediate, gated })
        : [],
    [trace, scope, position, top, modelIndex, intermediate, gated],
  );
  const details = useNeeds(trace, needs);
  const built = useMemo(
    () =>
      trace
        ? buildScope(
            scope,
            {
              trace,
              position,
              vocab: spec?.vocabSize ?? 0,
              intermediate,
              positions: spec?.position ?? 'none',
              modelStep: modelIndex,
              loaded: details.loaded,
            },
            run.text,
          )
        : null,
    [trace, scope, position, spec, intermediate, modelIndex, details.loaded, run.text],
  );
  const scopeTotal = top ? (built?.calc.steps.length ?? 0) : steps.length;
  const last = Math.max(0, scopeTotal - 1);
  const index = top ? Math.min(top.index, last) : modelIndex;
  const focus: PartFocus | null = top
    ? { keep: scopeKeep(scope) ?? [], lit: built?.lights[index] ?? [] }
    : null;

  useEffect(() => {
    if (!active || !playing || !trace || running || !top) return;
    const timer = setTimeout(() => {
      if (index < last) setStack((items) => withIndex(items, index + 1));
      else if (loop) setStack((items) => withIndex(items, 0));
      else setPlaying(false);
    }, BASE_DELAY / speed);
    return () => clearTimeout(timer);
    // setStack only depends on the trace, which is listed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, playing, trace, running, top, index, last, loop, speed]);

  useEffect(() => {
    if (!active || !playing || !trace || running || top) return;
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
    trace,
    running,
    top,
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
    const clamped = Math.max(0, Math.min(last, next));
    if (top) setStack((items) => withIndex(items, clamped));
    else setCurrent(clamped);
  };
  /** Opens a part below the one shown, at its first step. */
  const zoomIn = (target: Scope) => {
    setPlaying(false);
    // From the whole model, the model's own step moves to the part opened.
    if (!top && trace) {
      if (target.kind === 'embedding') setCurrent(1);
      else if (target.kind === 'layer') setCurrent(target.layer + 2);
      else if (target.kind === 'output') setCurrent(steps.length - 1);
    }
    setStack((items) => [...items, { scope: target, index: 0 }]);
  };
  /** Goes back up to the part at `depth`, 0 being the whole model. */
  const zoomTo = (depth: number) => {
    setPlaying(false);
    setStack((items) => items.slice(0, depth));
  };
  /** A click in the 3D view opens the part under the pointer, one level down. */
  const pick = (target: ElementTarget | null, point: number | null) => {
    if (!target || !trace || !spec) return;
    const opened = clickedScope(scope, target, point, {
      layers: trace.layerCount,
      heads: trace.headCount,
      kvHeads: spec.kvHeads,
      intermediate: spec.intermediateSize,
      pointsPerLayer: pointsPerLayer(spec.intermediateSize),
      normRoles: (layer) => normRolesFor(spec, layer),
    });
    if (opened) zoomIn(opened);
  };
  const trail = [MODEL, ...stack.map((item) => item.scope)].map((entry) => scopeName(entry, trace));
  const stepBy = (delta: number) => {
    setPlaying(false);
    go(index + delta);
  };
  const togglePlay = () => {
    if (!playing && index === last) go(0);
    setPlaying((value) => !value);
  };
  /** Runs a text and waits at its first step. */
  const play = (input: string) =>
    void start(input).then((result) => {
      if (!result) return;
      setCurrent(0);
      setPlaying(false);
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
    ranText: run.text,
    error: run.error,
    missingPackages: run.missingPackages,
    running,
    canRun,
    steps,
    /** The whole model's step, which the 3D view follows when no part is zoomed into. */
    modelIndex,
    index,
    total: scopeTotal,
    step,
    last,
    scope,
    depth: stack.length,
    trail,
    zoomIn,
    zoomTo,
    pick,
    focus,
    built,
    detailError: details.error,
    detailBusy: details.busy,
    position,
    setPosition: setPicked,
    playing,
    loop,
    setLoop,
    writing,
    setWriting,
    speed,
    setSpeed,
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
        total={pass.total}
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
        {trace?.next && !pass.depth ? (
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

/** The steps of the part shown, down the left side, with the way back up above them. */
function StepRail({
  pass,
  ablations,
}: {
  pass: TransformerPassState;
  ablations: TransformerAblations;
}) {
  const { trace, steps, index, playing, built, depth } = pass;
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    list.current?.querySelector('[aria-current="step"]')?.scrollIntoView({ block: 'nearest' });
  }, [index, depth]);
  if (!trace) return null;
  const titles = depth
    ? (built?.calc.steps.map((entry) => entry.title) ?? [])
    : steps.map((entry) => stepTitle(entry));
  return (
    <div className={`${overlay.card} ${own.rail}`}>
      {depth ? (
        <div className={own.trail}>
          <ZoomTrail names={pass.trail} onGo={pass.zoomTo} />
        </div>
      ) : null}
      <ol ref={list} className={styles.steps} aria-label="Steps">
        {depth && !built ? <li className={own.reading}>Reading the numbers…</li> : null}
        {titles.map((title, at) => (
          <li key={at}>
            <button
              type="button"
              className={styles.stepItem}
              aria-current={at === index ? 'step' : undefined}
              data-passed={at < index || undefined}
              data-playing={(playing && at === index) || undefined}
              onClick={() => {
                pass.setPlaying(false);
                pass.go(at);
              }}
            >
              <span className={styles.stepMark}>
                <span>{at + 1}</span>
              </span>
              <span className={styles.stepText}>
                <span className={styles.stepTitle}>{title}</span>
                {depth ? null : (
                  <span className={styles.stepShape}>
                    {stepCaption(trace, steps[at]!, ablations)}
                  </span>
                )}
              </span>
            </button>
          </li>
        ))}
      </ol>
      <p className={styles.weightsNote}>
        {weightsNote(trace)} The pass took {trace.elapsedMs.toLocaleString('en-US')} ms.
      </p>
    </div>
  );
}

/** The calculation of the step the pass is at, down the right side. */
function CalcSide({ pass }: { pass: TransformerPassState }) {
  const { trace, built, scope, position } = pass;
  if (!trace) return null;
  const followsToken =
    scope.kind !== 'model' &&
    scope.kind !== 'output' &&
    scope.kind !== 'finalNorm' &&
    scope.kind !== 'logit';
  return (
    <CalcCard
      title={`${scopeName(scope, trace)}${followsToken ? ` for ${tokenName(trace, position)}` : ''}`}
      subtitle={
        <label className={own.tokenPick}>
          Token
          <select
            value={position}
            onChange={(event) => pass.setPosition(Number(event.target.value))}
            aria-label="Token to follow"
          >
            {trace.tokens.map((token, at) => (
              <option key={at} value={at}>
                {at + 1}. {visibleText(token.text)}
              </option>
            ))}
          </select>
          <span>Click a step to see why it is done. Underlined numbers open their sums.</span>
        </label>
      }
      busy={pass.detailBusy}
      error={pass.detailError}
    >
      {built ? (
        <PlainCalcView
          calc={built.calc}
          current={pass.index}
          onStep={(at) => {
            pass.setPlaying(false);
            pass.go(at);
          }}
          onOpen={pass.zoomIn}
        />
      ) : (
        <p className={own.reading}>Reading the numbers…</p>
      )}
    </CalcCard>
  );
}

/**
 * The pass drawn over the 3D view: the input and controls on top, the steps on the left
 * and the calculation of the current step on the right.
 */
export function TransformerPassOverlay({
  pass,
  ablations,
}: {
  pass: TransformerPassState;
  ablations: TransformerAblations;
}): ReactNode {
  return (
    <PassLayout
      leftWidth={220}
      top={<PassBar pass={pass} />}
      left={<StepRail pass={pass} ablations={ablations} />}
      right={pass.trace ? <CalcSide pass={pass} /> : null}
      wide
    />
  );
}

/** Where the weights came from, in a sentence. */
function weightsNote(trace: InferenceTrace): string {
  const ran = `run in ${trace.dtype} on ${trace.device}.`;
  const adapted = trace.adapted;
  if (!adapted) return `Trained weights, ${ran}`;
  const kept = adapted.sameAsCheckpoint
    ? 'It predicts what the checkpoint does: added parts pass the stream on until they are trained.'
    : 'Parts that changed shape no longer fit, so it predicts differently from the checkpoint.';
  return `Your edited model, started from the checkpoint’s trained weights. ${kept} ${ran[0]!.toUpperCase()}${ran.slice(1)}`;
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

/** Replaces the step of the part zoomed into last. */
function withIndex(stack: Zoomed[], index: number): Zoomed[] {
  if (!stack.length) return stack;
  const next = stack.slice();
  next[next.length - 1] = { ...next[next.length - 1]!, index };
  return next;
}

/** The norms a layer has, by where they sit: before each part or after it. */
function normRolesFor(spec: ArchitectureSpec, _layer: number): NormRole[] {
  return spec.normPlacement === 'pre' ? ['attention', 'mlp'] : ['attentionOut', 'mlpOut'];
}
