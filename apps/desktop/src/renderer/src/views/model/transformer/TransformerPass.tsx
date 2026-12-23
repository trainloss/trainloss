import type { ArchitectureSpec } from '@trainloss/models';
import {
  mlpPointsPerLayer as pointsPerLayer,
  visibleText,
  type ElementTarget,
  type PartFocus,
} from '@trainloss/viz';
import { Download as DownloadIcon, PenLine, Play, Save, Trash2, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { modelDownloadId } from '@shared/hub';
import { weightFiles } from '@shared/model-files';
import type { ModelInfo } from '@shared/models';
import { errorMessage } from '../../../lib/bridge';
import { isActive, progressOf, useDownloads } from '../../../state/downloads';
import { callEngine, missingPackagesOf } from '../../../state/engine';
import type { TransformerAblations } from '../../../state/model-edits';
import { notify } from '../../../state/notifications';
import { useSavedInputs } from '../../../state/saved-inputs';
import { useTabState } from '../../../state/tab-memory';
import { IconButton } from '../../../ui/IconButton';
import { tip } from '../../../ui/Tooltip';
import { count, num } from '../calc/plain';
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
import { engineSource, missingModel } from '../weights';
import { buildScope, LAYERS_GROUP } from './calc';
import type { NormRole } from './detail';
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
import { smallPass, smallLoaded } from './small/details';
import { smallText } from './small/lesson';
import { smallAblation, toFullParts, toSmallScope } from './small/mapping';
import type { SmallShape } from './small/model';
import type { Trained } from './small/train';
import { useSmallModel } from './small/useSmallModel';
import own from './Transformer.module.css';

export const PRESETS = [
  { name: 'Capital', text: 'The capital of France is' },
  { name: 'Counting', text: 'One, two, three, four,' },
  { name: 'Story', text: 'Once upon a time, there was a' },
  { name: 'Code', text: 'def add(a, b):\n    return' },
];

const BASE_DELAY = 1500;

interface RunState {
  trace: InferenceTrace | null;
  /** The edits and ablations the trace ran with, as text. */
  settings: string;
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
  const settingsKey = JSON.stringify({ config, ablations });
  const [run, setRun] = useTabState<RunState>('pass.run', {
    trace: null,
    settings: settingsKey,
    text: '',
    error: null,
    missingPackages: [],
  });
  const [running, setRunning] = useState(false);
  const [current, setCurrent] = useTabState('pass.step', 0);
  // A pass waits at its first step until the reader plays it or steps through it.
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useTabState('pass.loop', false);
  const [writing, setWriting] = useTabState('pass.writing', false);
  const [speed, setSpeed] = useTabState<Speed>('pass.speed', 1);
  const lastText = useRef<string | null>(run.trace ? run.text : null);
  const loadedInfo = useRef<ModelInfo | null>(null);
  const closed = useRef<AbortController | null>(null);

  const canRun = Boolean(info && weightFiles(info.files) && info.hasTokenizer);
  const missing = info ? missingModel(info) : null;
  const download = useDownloads((state) =>
    missing
      ? (state.items.find((item) => item.id === modelDownloadId(missing) && isActive(item)) ?? null)
      : null,
  );

  const start = useCallback(
    async (input: string) => {
      if (!info || !input.trim()) return null;
      loadedInfo.current = info;
      lastText.current = input;
      setRunning(true);
      try {
        const trace = await runTrace(info, input, {
          ablate: ablations,
          config,
          ...(closed.current ? { signal: closed.current.signal } : {}),
        });
        setRun({ trace, settings: settingsKey, text: input, error: null, missingPackages: [] });
        return trace;
      } catch (error) {
        setRun({
          trace: null,
          settings: settingsKey,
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

  // A model the first run downloads is not run once its view is gone.
  useEffect(() => {
    const controller = new AbortController();
    closed.current = controller;
    return () => controller.abort();
  }, []);

  // Opening the pass loads the model in the background, so Run only runs the text.
  useEffect(() => {
    if (!active || !info || !canRun) return;
    loadedInfo.current = info;
    preloadModel(info, config);
    // The settings key stands for the config.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, info, canRun, settingsKey]);

  // Edits and ablations rerun the last text.
  const ranWith = useRef(run.settings);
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
  const [zoomState, setZoomState] = useTabState<{ traceId: number | null; stack: Zoomed[] }>(
    'pass.zoom',
    {
      traceId: null,
      stack: [],
    },
  );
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
  const [picked, setPicked] = useTabState<number | null>('pass.position', null);
  const tokenCount = trace?.tokens.length ?? 0;
  const position = picked !== null && picked < tokenCount ? picked : Math.max(0, tokenCount - 1);

  // The calculation is written with a small model of the same design, trained on the text,
  // so every vector it shows has a few numbers instead of hundreds.
  const lesson = useMemo(
    () =>
      trace && spec
        ? smallText(
            trace.tokens,
            trace.next?.map((entry) => ({ id: entry.id, text: trace.texts.get(entry.id) ?? '' })) ??
              null,
            spec.stack === 'decoder',
          )
        : null,
    [trace, spec],
  );
  const small = useSmallModel(spec, lesson);
  const trained = small.trained;
  // The training step whose weights the calculation uses: the last unless one is picked.
  const [snapshotPick, setSnapshotPick] = useTabState<{ of: Trained; index: number } | null>(
    'pass.snapshot',
    null,
  );
  const snapshot =
    trained && snapshotPick?.of === trained
      ? snapshotPick.index
      : Math.max(0, (trained?.snapshots.length ?? 1) - 1);
  const setSnapshot = (index: number) => {
    if (trained) setSnapshotPick({ of: trained, index });
  };
  const ablationKey = JSON.stringify(ablations);
  const smallHeads = trained?.shape.heads ?? 1;
  const ablation = useMemo(
    () => smallAblation(ablations, trace?.headCount ?? 1, smallHeads),
    // The key stands for the ablations.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [ablationKey, trace, smallHeads],
  );
  const smallRun = useMemo(
    () =>
      trained && lesson && trace ? smallPass(trained, lesson, snapshot, trace, ablation) : null,
    [trained, lesson, snapshot, trace, ablation],
  );
  const calcTrace = smallRun?.trace ?? null;
  const needs = useMemo(
    () =>
      calcTrace && smallRun
        ? scopeNeeds(scope, position, calcTrace, top ? null : modelIndex, {
            intermediate: smallRun.shape.inner,
            gated: smallRun.shape.gated,
          })
        : [],
    [calcTrace, smallRun, scope, position, top, modelIndex],
  );
  const built = useMemo(
    () =>
      calcTrace && smallRun
        ? buildScope(
            scope,
            {
              trace: calcTrace,
              position,
              vocab: smallRun.shape.vocab,
              intermediate: smallRun.shape.inner,
              positions: spec?.position ?? 'none',
              modelStep: modelIndex,
              loaded: smallLoaded(smallRun, needs),
              loss: {
                terms: smallRun.loss.terms.map((term) => term.prob),
                value: smallRun.loss.value,
                task: smallRun.shape.causal ? 'next' : 'hidden',
              },
              readout: smallRun.shape.causal
                ? {
                    probs: smallRun.readout.map((states) => states[position]!),
                    target: smallRun.targets[position] ?? null,
                    norm: smallRun.params.finalNorm !== null,
                    project: smallRun.params.projectOut !== null,
                  }
                : null,
              training: trained
                ? {
                    step: smallRun.step,
                    last: trained.snapshots[trained.snapshots.length - 1]!.step,
                    next: smallRun.trained,
                  }
                : null,
            },
            run.text,
          )
        : null,
    [calcTrace, smallRun, scope, position, spec, modelIndex, needs, run.text, trained],
  );
  const scopeTotal = top ? (built?.calc.steps.length ?? 0) : steps.length;
  const last = Math.max(0, scopeTotal - 1);
  const index = top ? Math.min(top.index, last) : modelIndex;
  const realHeads = trace?.headCount ?? 1;
  const focus: PartFocus | null = top
    ? {
        keep: toFullParts(scopeKeep(scope) ?? [], realHeads, smallHeads),
        lit: toFullParts(built?.lights[index] ?? [], realHeads, smallHeads),
      }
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
    setCurrent,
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
      intermediate: trained?.shape.inner ?? spec.intermediateSize,
      pointsPerLayer: pointsPerLayer(spec.intermediateSize),
      normRoles: (layer) => normRolesFor(spec, layer),
    });
    if (opened) zoomIn(toSmallScope(opened, trace.headCount, smallHeads));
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

  const toStart = () => {
    setPlaying(false);
    go(0);
  };
  const keys = useRef({ stepBy, togglePlay, toStart, ready: Boolean(trace) });
  useEffect(() => {
    keys.current = { stepBy, togglePlay, toStart, ready: Boolean(trace) };
  });
  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (!keys.current.ready) return;
      passKeys(event, {
        previous: () => keys.current.stepBy(-1),
        next: () => keys.current.stepBy(1),
        toggle: () => keys.current.togglePlay(),
        start: () => keys.current.toStart(),
      });
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [active]);

  return {
    info,
    spec,
    config,
    text,
    setText,
    trace,
    ranText: run.text,
    error: run.error,
    missingPackages: run.missingPackages,
    running,
    canRun,
    /** Whether the model has to be downloaded before it can run. */
    missing: missing !== null,
    /** The download the run waits for, while it goes on. */
    download,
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
    /** The small model the calculation is written with, at the step picked. */
    small: smallRun,
    trained,
    snapshot,
    setSnapshot,
    detailError: small.error,
    detailBusy: small.busy,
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
        <IconButton label="Delete saved input" size="sm" onClick={() => remove(savedHere.id)}>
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
        className={overlay.run}
        disabled={!canRun || running || !text.trim()}
        {...tip('Run', { keys: 'Enter' })}
        onClick={() => pass.play(text)}
      >
        {running && pass.download ? (
          <>
            <DownloadIcon size={13} strokeWidth={2} aria-label="Downloading" />
            {Math.floor(progressOf(pass.download) * 100)}%
          </>
        ) : (
          <>
            <Play size={13} strokeWidth={2} />
            {running ? 'Running…' : 'Run'}
          </>
        )}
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
            label="Keep writing"
            size="sm"
            active={pass.writing}
            aria-pressed={pass.writing}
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

/**
 * The calculation of the step the pass is at, along the bottom of the view: every step of
 * the part shown, each with a note, the current one written out with its numbers.
 */
function CalcSide({
  pass,
  ablations,
}: {
  pass: TransformerPassState;
  ablations: TransformerAblations;
}) {
  const { trace, built, scope, position, steps, depth, small, trained, spec } = pass;
  if (!trace) return null;
  const counted = small?.trace ?? trace;
  const followsToken =
    scope.kind !== 'model' &&
    scope.kind !== 'output' &&
    scope.kind !== 'finalNorm' &&
    scope.kind !== 'logit';
  const elapsed = trace.elapsedMs.toLocaleString('en-US');
  return (
    <CalcCard
      title={`${scopeName(scope, counted)}${followsToken ? ` for ${tokenName(trace, position)}` : ''}`}
      info={small && trained && spec ? smallNote(spec, small.shape, trained.works) : null}
      trail={depth ? <ZoomTrail names={pass.trail} onGo={pass.zoomTo} /> : null}
      subtitle={
        <div className={own.calcControls}>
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
          </label>
          {small && trained ? (
            <label className={own.training}>
              Training step
              <input
                type="range"
                min={0}
                max={trained.snapshots.length - 1}
                step={1}
                value={pass.snapshot}
                aria-valuetext={`Step ${small.step} of ${trained.snapshots[trained.snapshots.length - 1]!.step}`}
                onChange={(event) => pass.setSnapshot(Number(event.target.value))}
              />
              <span className={own.trainingValue}>
                {small.step} of {trained.snapshots[trained.snapshots.length - 1]!.step}
              </span>
              <span>
                loss <span className={own.trainingValue}>{num(small.loss.value)}</span>
              </span>
              {small.trace.next?.[0] ? (
                <span>
                  next token{' '}
                  <span className={own.trainingValue}>
                    {visibleText(small.trace.texts.get(small.trace.next[0].id) ?? '')}{' '}
                    {percent(small.trace.next[0].prob)}
                  </span>
                </span>
              ) : null}
              <span>
                distance to the trained weights{' '}
                <span className={own.trainingValue}>{num(small.distance)}</span>
              </span>
            </label>
          ) : null}
          <span>Click a step to see why it is done. Underlined numbers open their sums.</span>
        </div>
      }
      note={`${weightsNote(trace)} ${
        trace.cached
          ? `Read back from an earlier run of this text, which took ${elapsed} ms.`
          : `The pass took ${elapsed} ms.`
      }`}
      busy={pass.detailBusy}
      error={pass.detailError}
    >
      {built ? (
        <PlainCalcView
          calc={built.calc}
          current={pass.index}
          captions={depth ? null : steps.map((step) => stepCaption(counted, step, ablations))}
          groupCaptions={
            depth ? null : { [LAYERS_GROUP]: layersCaption(counted, steps, ablations) }
          }
          onStep={(at) => {
            pass.setPlaying(false);
            pass.go(at);
          }}
          onOpen={pass.zoomIn}
        />
      ) : (
        <p className={own.reading}>Working out the numbers…</p>
      )}
    </CalcCard>
  );
}

/**
 * The pass written over the 3D view: the input and controls along the top, and the
 * calculation of the current step along the bottom, with the whole model between them.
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
      kind="transformer"
      top={<PassBar pass={pass} />}
      calc={pass.trace ? <CalcSide pass={pass} ablations={ablations} /> : null}
    />
  );
}

/** Where the calculation's numbers come from, for the tooltip on its title. */
function smallNote(spec: ArchitectureSpec, shape: SmallShape, works: boolean): string {
  const sizes = (hidden: number, heads: number, inner: number, vocab: number) =>
    `vectors of ${count(hidden)} numbers, ${count(heads)} heads, ${count(inner)} MLP units and ${count(vocab)} tokens`;
  return `Just for the explanation, these numbers come from a smaller model with the same ${spec.layers} layers and parts, trained on this text: ${sizes(shape.hidden, shape.heads, shape.inner, shape.vocab)}. In reality the model uses ${sizes(spec.hiddenSize, spec.heads, spec.intermediateSize, spec.vocabSize)}.${works ? '' : ' This text is too long for it to learn every token.'}`;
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

function stepCaption(
  trace: InferenceTrace,
  step: Step,
  ablations: TransformerAblations,
): string | null {
  switch (step.kind) {
    case 'tokens':
      return `${trace.tokens.length} tokens${trace.truncated ? ', cut' : ''}`;
    case 'embed':
      return `${trace.tokens.length} vectors`;
    case 'layer':
      return layerChange(step.layer, ablations);
    case 'output': {
      const top = trace.next?.[0];
      return top ? `${visibleText(trace.texts.get(top.id) ?? '')} · ${percent(top.prob)}` : '';
    }
  }
}

/** What is switched off in a layer, or null when all of it runs. */
function layerChange(layer: number, ablations: TransformerAblations): string | null {
  if (ablations.skip.includes(layer)) return 'skipped';
  const off = ablations.heads[String(layer)]?.length ?? 0;
  return off ? `${off} ${off === 1 ? 'head' : 'heads'} off` : null;
}

/** The note on the layers' row: the heads each has, then what is switched off where. */
function layersCaption(
  trace: InferenceTrace,
  steps: Step[],
  ablations: TransformerAblations,
): string {
  const notes = [`${trace.headCount} ${trace.headCount === 1 ? 'head' : 'heads'} each`];
  for (const step of steps) {
    if (step.kind !== 'layer') continue;
    const change = layerChange(step.layer, ablations);
    if (change) notes.push(`layer ${step.layer + 1}: ${change}`);
  }
  return notes.join(' · ');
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
