import type { Insets } from '@trainloss/viz';
import { ChevronLeft, ChevronRight, Pause, Play, Repeat, SkipBack } from 'lucide-react';
import {
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { IconButton } from '../../ui/IconButton';
import { tip } from '../../ui/Tooltip';
import styles from './CanvasOverlay.module.css';
import { modalOpen } from '../../ui/modal';

/** What a view can show: its structure, weights, tokenizer or a pass. */
export type ViewMode = 'architecture' | 'weights' | 'tokenizer' | 'pass';

export interface ModeOption {
  id: ViewMode;
  label: string;
  /** Why the mode is unavailable, when it is. */
  unavailable?: string | null;
}

/** The view switcher in the top left corner of a 3D view. */
export function ModeSwitch({
  modes,
  mode,
  onMode,
}: {
  modes: ModeOption[];
  mode: ViewMode;
  onMode(mode: ViewMode): void;
}) {
  return (
    <div className={styles.modes} role="tablist" aria-label="View">
      {modes.map(({ id, label, unavailable }) => (
        <button
          key={id}
          type="button"
          role="tab"
          aria-selected={mode === id}
          className={styles.mode}
          disabled={Boolean(unavailable)}
          {...tip(unavailable)}
          onClick={() => onMode(id)}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

const remembered = new Map<string, ViewMode>();

/** The view a model was last left on, so reopening it comes back to the same view. */
export function rememberedMode(source: string): ViewMode {
  return remembered.get(source) ?? 'architecture';
}

export function rememberMode(source: string, mode: ViewMode): void {
  remembered.set(source, mode);
}

/** Text over a 3D view reports the edges it covers, so the model frames beside it. */
export const InsetsContext = createContext<(insets: Insets | null) => void>(() => undefined);

const GAP = 12;
const STEPS_MIN = 150;
const CALC_MIN = 90;
const CALC_DEFAULT = 0.36;
const KEY_STEP = 16;

interface Sizes {
  /** Width of the steps down the left, in pixels. */
  steps: number;
  /** Height of the calculation along the bottom, as a share of the view's height. */
  calc: number;
}

function storageKey(kind: string): string {
  return `trainloss.pass.${kind}`;
}

function readSizes(kind: string, steps: number): Sizes {
  const fallback = { steps, calc: CALC_DEFAULT };
  try {
    const raw = window.localStorage.getItem(storageKey(kind));
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as Partial<Sizes>;
    return {
      steps: typeof parsed.steps === 'number' ? parsed.steps : fallback.steps,
      calc: typeof parsed.calc === 'number' ? parsed.calc : fallback.calc,
    };
  } catch {
    return fallback;
  }
}

function writeSizes(kind: string, sizes: Sizes): void {
  try {
    window.localStorage.setItem(storageKey(kind), JSON.stringify(sizes));
  } catch {
    // The sizes are a convenience; without storage they reset next time.
  }
}

/** A line along the inner edge of a text area, dragged to move that edge. */
function Edge({
  orientation,
  label,
  value,
  onMove,
  onDone,
  onReset,
}: {
  orientation: 'vertical' | 'horizontal';
  label: string;
  /** The size the edge sets, for assistive technology. */
  value: number;
  /** Moves the edge by a distance in pixels, from where the drag started. */
  onMove(delta: number, started: number): void;
  onDone(): void;
  onReset(): void;
}) {
  const drag = useRef<{ start: number; value: number } | null>(null);
  const vertical = orientation === 'vertical';
  return (
    <div
      role="separator"
      aria-orientation={orientation}
      aria-label={label}
      aria-valuenow={Math.round(value)}
      tabIndex={0}
      className={vertical ? styles.edgeX : styles.edgeY}
      onPointerDown={(event) => {
        event.preventDefault();
        event.currentTarget.setPointerCapture(event.pointerId);
        drag.current = { start: vertical ? event.clientX : event.clientY, value };
      }}
      onPointerMove={(event) => {
        const started = drag.current;
        if (!started) return;
        onMove((vertical ? event.clientX : event.clientY) - started.start, started.value);
      }}
      onPointerUp={(event) => {
        if (!drag.current) return;
        drag.current = null;
        event.currentTarget.releasePointerCapture(event.pointerId);
        onDone();
      }}
      onDoubleClick={onReset}
      onKeyDown={(event) => {
        const keys = vertical ? ['ArrowLeft', 'ArrowRight'] : ['ArrowUp', 'ArrowDown'];
        const index = keys.indexOf(event.key);
        if (index < 0) return;
        event.preventDefault();
        onMove(index === 0 ? -KEY_STEP : KEY_STEP, value);
        onDone();
      }}
    />
  );
}

/**
 * Text over a 3D view, with no panels: the controls in a row along the top, the steps down
 * the left and the calculation along the bottom, each written straight onto the view. The
 * inner edges of the steps and the calculation drag to resize them, and the model frames
 * in the space they leave. Only the text takes the pointer.
 */
export function PassLayout({
  kind,
  top,
  steps = null,
  calc = null,
  stepsWidth = 210,
}: {
  /** Which pass this is, so each keeps the sizes it was given. */
  kind: 'network' | 'transformer';
  top: ReactNode;
  steps?: ReactNode;
  calc?: ReactNode;
  /** The width of the steps until the reader drags it. */
  stepsWidth?: number;
}) {
  const report = useContext(InsetsContext);
  const layer = useRef<HTMLDivElement>(null);
  const topRef = useRef<HTMLDivElement>(null);
  const stepsRef = useRef<HTMLDivElement>(null);
  const calcRef = useRef<HTMLDivElement>(null);
  const [sizes, setSizes] = useState(() => readSizes(kind, stepsWidth));
  const [bounds, setBounds] = useState({ width: 0, height: 0 });
  const current = useRef(sizes);
  const hasSteps = Boolean(steps);
  const hasCalc = Boolean(calc);
  useEffect(() => {
    current.current = sizes;
  }, [sizes]);

  // The sizes as drawn: within the view, whatever size it has now.
  const stepsMax = Math.max(STEPS_MIN, bounds.width * 0.45);
  const shownSteps = Math.round(Math.min(stepsMax, Math.max(STEPS_MIN, sizes.steps)));
  const calcHeight = Math.round(
    Math.min(bounds.height * 0.75, Math.max(CALC_MIN, sizes.calc * bounds.height)),
  );

  useLayoutEffect(() => {
    const element = layer.current;
    const canvas = element?.parentElement;
    if (!element || !canvas) return;
    const measure = () => {
      setBounds({ width: element.clientWidth, height: element.clientHeight });
      const box = canvas.getBoundingClientRect();
      const edge = (ref: typeof topRef) => ref.current?.getBoundingClientRect() ?? null;
      const topBox = edge(topRef);
      const stepsBox = edge(stepsRef);
      const calcBox = edge(calcRef);
      report({
        top: topBox ? Math.max(0, topBox.bottom - box.top + GAP) : 0,
        left: stepsBox && stepsBox.width ? Math.max(0, stepsBox.right - box.left + GAP) : 0,
        right: 0,
        bottom: calcBox && calcBox.height ? Math.max(0, box.bottom - calcBox.top + GAP) : 0,
      });
    };
    // The observer reports every element once as it starts, so this also measures now.
    const observer = new ResizeObserver(measure);
    for (const item of [canvas, element, topRef.current, stepsRef.current, calcRef.current]) {
      if (item) observer.observe(item);
    }
    return () => observer.disconnect();
  }, [report, hasSteps, hasCalc]);

  useEffect(() => () => report(null), [report]);

  const save = () => writeSizes(kind, current.current);

  return (
    <div
      ref={layer}
      className={styles.layout}
      data-steps={steps ? true : undefined}
      style={{
        ['--steps-width' as string]: `${shownSteps}px`,
        ['--calc-height' as string]: `${calcHeight}px`,
      }}
    >
      <div ref={topRef} className={styles.top}>
        {top}
      </div>
      {steps ? (
        <div ref={stepsRef} className={styles.steps}>
          {steps}
          <Edge
            orientation="vertical"
            label="Width of the steps"
            value={shownSteps}
            onMove={(delta, started) =>
              setSizes((value) => ({
                ...value,
                steps: Math.min(stepsMax, Math.max(STEPS_MIN, started + delta)),
              }))
            }
            onDone={save}
            onReset={() => {
              setSizes((value) => ({ ...value, steps: stepsWidth }));
              writeSizes(kind, { ...current.current, steps: stepsWidth });
            }}
          />
        </div>
      ) : null}
      {calc ? (
        <div ref={calcRef} className={styles.calc}>
          <Edge
            orientation="horizontal"
            label="Height of the calculation"
            value={calcHeight}
            onMove={(delta, started) =>
              setSizes((value) => ({
                ...value,
                calc:
                  bounds.height > 0
                    ? Math.min(0.75, Math.max(CALC_MIN, started - delta) / bounds.height)
                    : value.calc,
              }))
            }
            onDone={save}
            onReset={() => {
              setSizes((value) => ({ ...value, calc: CALC_DEFAULT }));
              writeSizes(kind, { ...current.current, calc: CALC_DEFAULT });
            }}
          />
          {calc}
        </div>
      ) : null}
    </div>
  );
}

export const SPEEDS = [0.5, 1, 2, 4] as const;
export type Speed = (typeof SPEEDS)[number];

/** Play, pause and step through a pass. */
export function Transport({
  playing,
  ready,
  index,
  total,
  canNext,
  loop,
  speed,
  onPlay,
  onGo,
  onLoop,
  onSpeed,
  children,
}: {
  playing: boolean;
  /** False while there is nothing to play yet. */
  ready: boolean;
  index: number;
  total: number;
  canNext: boolean;
  loop: boolean;
  speed: Speed;
  onPlay(): void;
  onGo(index: number): void;
  onLoop(): void;
  onSpeed(speed: Speed): void;
  /** More buttons, after the loop button. */
  children?: ReactNode;
}) {
  return (
    <div className={styles.transport} role="toolbar" aria-label="Pass controls">
      <IconButton
        label="Back to the start"
        keys="Home"
        size="sm"
        disabled={!ready}
        onClick={() => onGo(0)}
      >
        <SkipBack size={14} strokeWidth={1.8} />
      </IconButton>
      <IconButton
        label="Previous step"
        keys="←"
        size="sm"
        disabled={!ready || index === 0}
        onClick={() => onGo(index - 1)}
      >
        <ChevronLeft size={16} strokeWidth={1.8} />
      </IconButton>
      <button
        type="button"
        className={styles.play}
        disabled={!ready}
        aria-label={playing ? 'Pause' : 'Play'}
        {...tip(playing ? 'Pause' : 'Play', { keys: 'Space' })}
        onClick={onPlay}
      >
        {playing ? <Pause size={15} strokeWidth={2} /> : <Play size={15} strokeWidth={2} />}
      </button>
      <IconButton
        label="Next step"
        keys="→"
        size="sm"
        disabled={!ready || !canNext}
        onClick={() => onGo(index + 1)}
      >
        <ChevronRight size={16} strokeWidth={1.8} />
      </IconButton>
      <IconButton label="Loop" size="sm" active={loop} aria-pressed={loop} onClick={onLoop}>
        <Repeat size={14} strokeWidth={1.8} />
      </IconButton>
      {children}
      <label className={styles.speed} {...tip('Speed')}>
        <span className={styles.hidden}>Speed</span>
        <select value={speed} onChange={(event) => onSpeed(Number(event.target.value) as Speed)}>
          {SPEEDS.map((option) => (
            <option key={option} value={option}>
              {option}×
            </option>
          ))}
        </select>
      </label>
      <span className={styles.counter}>{ready ? `${index + 1} / ${total}` : ''}</span>
    </div>
  );
}

/**
 * Left and Right step, Home goes back to the start and Space plays, unless a field has the
 * focus or a window is open over the view.
 */
export function passKeys(
  event: KeyboardEvent,
  actions: { previous(): void; next(): void; toggle(): void; start(): void },
): void {
  if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
  if (modalOpen()) return;
  const target = event.target instanceof Element ? event.target : null;
  if (target?.closest('input, textarea, select, [contenteditable]')) return;
  // Space on a focused button presses that button.
  if (event.key === ' ' && target?.closest('button')) return;
  if (event.key === 'ArrowRight') {
    event.preventDefault();
    actions.next();
  } else if (event.key === 'ArrowLeft') {
    event.preventDefault();
    actions.previous();
  } else if (event.key === 'Home') {
    event.preventDefault();
    actions.start();
  } else if (event.key === ' ') {
    event.preventDefault();
    actions.toggle();
  }
}
