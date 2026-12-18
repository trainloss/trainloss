import {
  planPass,
  type Ablations,
  type NetworkAnalysis,
  type NetworkDemo,
  type NetworkSpec,
  type NetworkWeights,
  type PassStep,
} from '@trainloss/models';
import { ChevronDown, ChevronUp, Pause, Play, Repeat, SkipBack } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { IconButton } from '../../../ui/IconButton';
import { absMax } from './colors';
import { firstValue, prepareInput, type InputValue } from './input';
import { InputPanel } from './InputPanel';
import styles from './Network.module.css';
import { StepInside } from './StepInside';
import { StepView, type UnitTarget } from './StepView';
import type { PassState } from './usePass';
import { MapCanvas } from './viz';

const SPEEDS = [0.5, 1, 2, 4] as const;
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
      size={40}
    />
  );
}

interface Props {
  spec: NetworkSpec;
  analysis: NetworkAnalysis;
  demo: NetworkDemo;
  weights: NetworkWeights;
  ablations: Ablations;
  pass: PassState;
  value: InputValue | null;
  onValue(value: InputValue): void;
  onToggleUnit(stepId: string, unit: number): void;
  /** Whether units of a step can be switched off, which the code can express. */
  canSilence(stepId: string): boolean;
  weightsNote: string | null;
}

/** An input running through the network, one step at a time, for as long as it plays. */
export function PassView({
  spec,
  analysis,
  demo,
  weights,
  pass,
  value,
  onValue,
  onToggleUnit,
  canSilence,
  weightsNote,
}: Props) {
  const plan = useMemo(() => planPass(spec), [spec]);
  const [current, setCurrent] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState<(typeof SPEEDS)[number]>(1);
  const [loop, setLoop] = useState(true);
  const [inside, setInside] = useState<{ open: boolean; target: UnitTarget | null }>({
    open: false,
    target: null,
  });
  const list = useRef<HTMLOListElement>(null);
  const shown = value ?? firstValue(demo, spec);

  const prepared = useMemo(() => {
    try {
      return { result: prepareInput(demo, spec, shown), error: null };
    } catch (error) {
      return { result: null, error: error instanceof Error ? error.message : String(error) };
    }
  }, [demo, spec, shown]);

  const total = plan.length;
  const last = total - 1;
  const index = Math.min(current, last);
  const step = pass.steps[index];
  const ready = (at: number) => Boolean(pass.steps[at]);

  // Plays forward, waiting for steps still running, and starts over at the end.
  useEffect(() => {
    if (!playing || inside.open) return;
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
  }, [playing, inside.open, index, last, speed, loop, pass.steps.length, demo, shown, onValue]);

  useEffect(() => {
    list.current?.querySelector('[aria-current="step"]')?.scrollIntoView({ block: 'nearest' });
  }, [index]);

  const go = (next: number) => {
    setCurrent(Math.max(0, Math.min(last, next)));
    setInside({ open: false, target: null });
  };

  const tokenIds = useMemo(() => {
    const input = prepared.result?.input;
    if (input?.kind !== 'tokens') return null;
    return input.sequences[input.sequences.length - 1]?.ids ?? null;
  }, [prepared]);

  return (
    <div
      className={styles.pass}
      tabIndex={-1}
      onKeyDown={(event) => {
        if ((event.target as HTMLElement).closest('input, textarea')) return;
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
        <InputPanel
          demo={demo}
          spec={spec}
          value={shown}
          letters={prepared.result?.letters ?? null}
          onChange={(next) => {
            onValue(next);
            setCurrent(0);
            setInside({ open: false, target: null });
          }}
        />
        <div className={styles.player} role="toolbar" aria-label="Pass controls">
          <IconButton label="Back to the input" size="sm" onClick={() => go(0)}>
            <SkipBack size={14} strokeWidth={1.8} />
          </IconButton>
          <IconButton
            label="Previous step (Up arrow)"
            size="sm"
            disabled={index === 0}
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
            aria-label={playing ? 'Pause (Space)' : 'Play (Space)'}
            title={playing ? 'Pause (Space)' : 'Play (Space)'}
            onClick={() => {
              if (!playing && index === last) setCurrent(0);
              setPlaying((value) => !value);
              setInside({ open: false, target: null });
            }}
          >
            {playing ? <Pause size={16} strokeWidth={2} /> : <Play size={16} strokeWidth={2} />}
          </button>
          <IconButton
            label="Next step (Down arrow)"
            size="sm"
            disabled={index === last || !ready(index + 1)}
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
          <span className={styles.counter}>
            {index + 1} / {total}
          </span>
        </div>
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
                    setPlaying(false);
                    if (at === index)
                      setInside((state) => ({ open: !state.open, target: state.target }));
                    else go(at);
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
        <p className={styles.weightsNote}>
          {weightsNote}
          {pass.elapsedMs !== null
            ? ` The pass took ${pass.elapsedMs.toLocaleString('en-US')} ms.`
            : ''}
        </p>
      </aside>

      <section className={styles.passMain} aria-live="polite">
        {prepared.error ? <p className={styles.error}>{prepared.error}</p> : null}
        {pass.error ? <p className={styles.error}>{pass.error}</p> : null}
        {!step && !pass.error ? (
          <p className={styles.muted}>
            {pass.running
              ? `Running step ${pass.steps.length + 1} of ${total}…`
              : 'Waiting for an input.'}
          </p>
        ) : null}
        {step && inside.open ? (
          <StepInside
            spec={spec}
            step={step}
            entry={analysis.layers[step.layer]!}
            weights={weights}
            target={inside.target}
            labels={index === last ? demo.labels : null}
            about={demo.about}
            onTarget={(target) => setInside({ open: true, target })}
            onBack={() => setInside({ open: false, target: null })}
          />
        ) : null}
        {step && !inside.open ? (
          <StepView
            step={step}
            index={index}
            total={total}
            entry={analysis.layers[step.layer]!}
            labels={demo.labels}
            ids={tokenIds}
            last={index === last}
            canSilence={canSilence(step.id)}
            onInside={(target) => {
              setPlaying(false);
              setInside({ open: true, target });
            }}
            onToggleUnit={(unit) => onToggleUnit(step.id, unit)}
          />
        ) : null}
      </section>
    </div>
  );
}
