import type { Insets } from '@trainloss/viz';
import { ChevronLeft, ChevronRight, Pause, Play, Repeat, SkipBack } from 'lucide-react';
import {
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useRef,
  type ReactNode,
} from 'react';
import { IconButton } from '../../ui/IconButton';
import styles from './CanvasOverlay.module.css';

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
          title={unavailable ?? undefined}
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

/** Panels over a 3D view report the edges they cover, so the model frames beside them. */
export const InsetsContext = createContext<(insets: Insets | null) => void>(() => undefined);

const GAP = 8;

/**
 * Panels over a 3D view: a bar along the top, a column down the left and, when given,
 * one down the right, with the model in the space between them. Everything outside the
 * panels passes the pointer through to the view.
 */
export function PassLayout({
  top,
  left,
  right = null,
  wide = false,
  leftWidth = 232,
}: {
  top: ReactNode;
  left: ReactNode;
  right?: ReactNode;
  /** Widens the right column, for a closer look at one step. */
  wide?: boolean;
  leftWidth?: number;
}) {
  const report = useContext(InsetsContext);
  const layer = useRef<HTMLDivElement>(null);
  const topRef = useRef<HTMLDivElement>(null);
  const leftRef = useRef<HTMLDivElement>(null);
  const rightRef = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    const element = layer.current;
    const canvas = element?.parentElement;
    if (!element || !canvas) return;
    const measure = () => {
      const box = canvas.getBoundingClientRect();
      const edge = (ref: typeof topRef) => ref.current?.getBoundingClientRect() ?? null;
      const topBox = edge(topRef);
      const leftBox = edge(leftRef);
      const rightBox = edge(rightRef);
      report({
        top: topBox ? Math.max(0, topBox.bottom - box.top + GAP) : 0,
        left: leftBox && leftBox.width ? Math.max(0, leftBox.right - box.left + GAP) : 0,
        right: rightBox && rightBox.width ? Math.max(0, box.right - rightBox.left + GAP) : 0,
        bottom: 0,
      });
    };
    measure();
    const observer = new ResizeObserver(measure);
    for (const item of [canvas, topRef.current, leftRef.current, rightRef.current]) {
      if (item) observer.observe(item);
    }
    return () => observer.disconnect();
  }, [report, wide]);

  useEffect(() => () => report(null), [report]);

  return (
    <div
      ref={layer}
      className={styles.layout}
      data-wide={wide || undefined}
      data-right={right ? true : undefined}
      style={{ ['--left-width' as string]: `${leftWidth}px` }}
    >
      <div ref={topRef} className={styles.top}>
        {top}
      </div>
      <div ref={leftRef} className={styles.left}>
        {left}
      </div>
      {right ? (
        <div ref={rightRef} className={styles.right}>
          {right}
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
      <IconButton label="Back to the start" size="sm" disabled={!ready} onClick={() => onGo(0)}>
        <SkipBack size={14} strokeWidth={1.8} />
      </IconButton>
      <IconButton
        label="Previous step (Left arrow)"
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
        aria-label={playing ? 'Pause (Space)' : 'Play (Space)'}
        title={playing ? 'Pause (Space)' : 'Play (Space)'}
        onClick={onPlay}
      >
        {playing ? <Pause size={15} strokeWidth={2} /> : <Play size={15} strokeWidth={2} />}
      </button>
      <IconButton
        label="Next step (Right arrow)"
        size="sm"
        disabled={!ready || !canNext}
        onClick={() => onGo(index + 1)}
      >
        <ChevronRight size={16} strokeWidth={1.8} />
      </IconButton>
      <IconButton
        label={loop ? 'Stop after one pass' : 'Keep looping'}
        size="sm"
        active={loop}
        onClick={onLoop}
      >
        <Repeat size={14} strokeWidth={1.8} />
      </IconButton>
      {children}
      <label className={styles.speed}>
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

/** The Left and Right keys step and Space plays, unless a field has the focus. */
export function passKeys(
  event: KeyboardEvent,
  actions: { previous(): void; next(): void; toggle(): void },
): void {
  if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
  const target = event.target instanceof Element ? event.target : null;
  if (target?.closest('input, textarea, select, [contenteditable], [role="dialog"]')) return;
  // Space on a focused button presses that button.
  if (event.key === ' ' && target?.closest('button')) return;
  if (event.key === 'ArrowRight') {
    event.preventDefault();
    actions.next();
  } else if (event.key === 'ArrowLeft') {
    event.preventDefault();
    actions.previous();
  } else if (event.key === ' ') {
    event.preventDefault();
    actions.toggle();
  }
}
