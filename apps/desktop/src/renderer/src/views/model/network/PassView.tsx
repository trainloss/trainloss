import { planPass, type NetworkDemo, type NetworkSpec, type PassStep } from '@trainloss/models';
import { useEffect, useMemo, useRef, useState } from 'react';
import { passKeys, PassLayout, Transport, type Speed } from '../CanvasOverlay';
import overlay from '../CanvasOverlay.module.css';
import { absMax } from './colors';
import { firstValue, prepareInput, type InputValue, type PreparedInput } from './input';
import { InputPanel } from './InputPanel';
import styles from './Network.module.css';
import type { UnitPick } from './unit-calc';
import type { PassState } from './usePass';
import { MapCanvas } from './viz';

const BASE_DELAY = 1500;

function StepThumb({ step }: { step: PassStep | undefined }) {
  if (!step) return <span className={styles.thumbEmpty} />;
  const { output } = step;
  let values: Float32Array;
  let width: number;
  let height: number;
  if (output.shape.length === 3) {
    [, height, width] = output.shape as [number, number, number];
    // Color input shows its first channel; maps show the first map.
    values = output.data.subarray(0, width * height);
  } else if (output.shape.length === 2) {
    [height, width] = output.shape as [number, number];
    const columns = Math.min(width, 32);
    const rows = Math.min(height, 12);
    values = new Float32Array(rows * columns);
    for (let row = 0; row < rows; row += 1) {
      for (let column = 0; column < columns; column += 1) {
        values[row * columns + column] =
          output.data[row * width + Math.floor((column * width) / columns)]!;
      }
    }
    width = columns;
    height = rows;
  } else {
    width = Math.min(output.data.length, 32);
    height = Math.ceil(Math.min(output.data.length, 256) / width);
    values = new Float32Array(width * height);
    values.set(output.data.subarray(0, width * height));
  }
  return (
    <MapCanvas
      values={values}
      width={width}
      height={height}
      scale={absMax(values) || 1}
      size={34}
    />
  );
}

interface PlayerOptions {
  spec: NetworkSpec;
  demo: NetworkDemo;
  pass: PassState;
  value: InputValue | null;
  onValue(value: InputValue): void;
  /** False while the view shows something else: playback and keys pause. */
  active: boolean;
}

/** Plays a network's pass one step at a time, waiting for steps still running. */
export function useNetworkPlayer({ spec, demo, pass, value, onValue, active }: PlayerOptions) {
  const plan = useMemo(() => planPass(spec), [spec]);
  const [current, setCurrent] = useState(0);
  // A pass waits at its first step until the reader plays it or steps through it.
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<Speed>(1);
  const [loop, setLoop] = useState(false);
  // The value whose calculation is open. It stays picked from step to step while it
  // still points at a value, so its calculation follows the pass.
  const [inside, setInside] = useState<{ open: boolean; target: UnitPick | null }>({
    open: false,
    target: null,
  });
  const shown = value ?? firstValue(demo, spec);

  const total = plan.length;
  const last = total - 1;
  const index = Math.min(current, last);
  const step = pass.steps[index];
  const ready = (at: number) => Boolean(pass.steps[at]);

  useEffect(() => {
    if (!active || !playing) return;
    const delay = BASE_DELAY / speed;
    const timer = setTimeout(
      () => {
        if (index < last) {
          if (ready(index + 1)) setCurrent(index + 1);
          return;
        }
        if (!loop) {
          setPlaying(false);
          return;
        }
        // Reading text, the window moves on to the next letter each time around.
        if (demo.input.kind === 'letters' && shown.kind === 'text' && shown.text.length > 1) {
          onValue({ ...shown, position: (shown.position + 1) % shown.text.length });
        }
        setCurrent(0);
      },
      index === last ? delay * 1.8 : delay,
    );
    return () => clearTimeout(timer);
    // `ready` reads pass.steps, which the length tracks.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, playing, index, last, speed, loop, pass.steps.length, demo, shown, onValue]);

  const go = (next: number) => setCurrent(Math.max(0, Math.min(last, next)));
  const stepBy = (delta: number) => {
    if (delta > 0 && !ready(index + delta)) return;
    setPlaying(false);
    go(index + delta);
  };
  const togglePlay = () => {
    if (!playing && index === last) setCurrent(0);
    setPlaying((value) => !value);
  };
  const restart = () => {
    setCurrent(0);
    setPlaying(false);
    setInside({ open: false, target: null });
  };

  const keys = useRef({ stepBy, togglePlay });
  useEffect(() => {
    keys.current = { stepBy, togglePlay };
  });
  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) =>
      passKeys(event, {
        previous: () => keys.current.stepBy(-1),
        next: () => keys.current.stepBy(1),
        toggle: () => keys.current.togglePlay(),
      });
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [active]);

  return {
    plan,
    shown,
    index,
    last,
    total,
    step,
    playing,
    setPlaying,
    speed,
    setSpeed,
    loop,
    setLoop,
    inside,
    setInside,
    go,
    stepBy,
    togglePlay,
    restart,
    ready,
  };
}

export type NetworkPlayer = ReturnType<typeof useNetworkPlayer>;

/** The input made ready for the network, or why it could not be. */
export type PreparedResult =
  { result: PreparedInput; error: null } | { result: null; error: string };

export function usePreparedInput(
  demo: NetworkDemo,
  spec: NetworkSpec,
  shown: InputValue,
): PreparedResult {
  return useMemo(() => {
    try {
      return { result: prepareInput(demo, spec, shown), error: null };
    } catch (error) {
      return { result: null, error: error instanceof Error ? error.message : String(error) };
    }
  }, [demo, spec, shown]);
}

interface Props {
  spec: NetworkSpec;
  demo: NetworkDemo;
  pass: PassState;
  player: NetworkPlayer;
  prepared: PreparedResult;
  onValue(value: InputValue): void;
  weightsNote: string | null;
}

/**
 * The pass drawn over the 3D view: controls on top, the input and steps on the left. What
 * the current step does is written in the scene itself, by `NetworkPassNote`.
 */
export function NetworkPassOverlay({
  spec,
  demo,
  pass,
  player,
  prepared,
  onValue,
  weightsNote,
}: Props) {
  const { plan, shown, index, last, total, playing } = player;
  const list = useRef<HTMLOListElement>(null);

  useEffect(() => {
    list.current?.querySelector('[aria-current="step"]')?.scrollIntoView({ block: 'nearest' });
  }, [index]);

  const top = (
    <div className={overlay.bar}>
      <Transport
        playing={playing}
        ready
        index={index}
        total={total}
        canNext={index < last && player.ready(index + 1)}
        loop={player.loop}
        speed={player.speed}
        onPlay={player.togglePlay}
        onGo={(next) => {
          player.setPlaying(false);
          player.go(next);
        }}
        onLoop={() => player.setLoop(!player.loop)}
        onSpeed={player.setSpeed}
      />
      <p className={styles.barNote}>
        {pass.running ? `Running step ${pass.steps.length + 1} of ${total}…` : weightsNote}
        {!pass.running && pass.elapsedMs !== null
          ? ` The pass took ${pass.elapsedMs.toLocaleString('en-US')} ms.`
          : ''}
      </p>
    </div>
  );

  const left = (
    <div className={`${overlay.card} ${styles.passRail}`}>
      <InputPanel
        demo={demo}
        spec={spec}
        value={shown}
        letters={prepared.result?.letters ?? null}
        onChange={(next) => {
          onValue(next);
          player.restart();
        }}
      />
      <ol ref={list} className={styles.steps} aria-label="Steps">
        {plan.map((planned, at) => {
          const done = pass.steps[at];
          return (
            <li key={planned.id}>
              <button
                type="button"
                className={styles.stepItem}
                aria-current={at === index ? 'step' : undefined}
                data-done={done ? true : undefined}
                data-passed={at < index || undefined}
                data-playing={(playing && at === index) || undefined}
                disabled={!done}
                onClick={() => {
                  player.setPlaying(false);
                  player.go(at);
                }}
              >
                <StepThumb step={done} />
                <span className={styles.stepText}>
                  <span className={styles.stepTitle}>{planned.title}</span>
                  <span className={styles.stepShape}>
                    {done ? done.output.shape.join(' × ') : pass.running ? 'running…' : '—'}
                    {done?.skipped ? ' · skipped' : ''}
                    {done?.silenced.length ? ` · ${done.silenced.length} off` : ''}
                  </span>
                </span>
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );

  return <PassLayout leftWidth={256} top={top} left={left} />;
}
