import {
  planPass,
  type NetworkAnalysis,
  type NetworkDemo,
  type NetworkSpec,
  type NetworkWeights,
} from '@trainloss/models';
import type { MapPoint, NetworkFocus, NetworkTarget } from '@trainloss/viz';
import { PowerOff } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { useTabState } from '../../../state/tab-memory';
import { CalcCard, PlainCalcView, ZoomTrail } from '../calc/PlainCalc';
import { passKeys, PassLayout, Transport, type Speed } from '../CanvasOverlay';
import overlay from '../CanvasOverlay.module.css';
import { firstValue, prepareInput, type InputValue, type PreparedInput } from './input';
import { InputPanel } from './InputPanel';
import styles from './Network.module.css';
import {
  buildNetScope,
  netScopeKeep,
  netScopeName,
  type NetBuilt,
  type NetScope,
} from './plain-calc';
import type { PassState } from './usePass';

const BASE_DELAY = 1500;
const MODEL: NetScope = { kind: 'model' };

/** A part zoomed into, and the step of its own calculation the view is at. */
interface Zoomed {
  scope: NetScope;
  index: number;
}

interface PlayerOptions {
  spec: NetworkSpec;
  analysis: NetworkAnalysis;
  weights: NetworkWeights;
  demo: NetworkDemo;
  pass: PassState;
  value: InputValue | null;
  onValue(value: InputValue): void;
  /** False while the view shows something else: playback and keys pause. */
  active: boolean;
}

/** Replaces the step of the part zoomed into last. */
function withIndex(stack: Zoomed[], index: number): Zoomed[] {
  if (!stack.length) return stack;
  const next = stack.slice();
  next[next.length - 1] = { ...next[next.length - 1]!, index };
  return next;
}

/**
 * Plays a network's pass one step at a time, waiting for steps still running. Any step
 * can be zoomed into: a layer one map or position at a time, and any number of it with
 * every product of its sum.
 */
export function useNetworkPlayer({
  spec,
  analysis,
  weights,
  demo,
  pass,
  value,
  onValue,
  active,
}: PlayerOptions) {
  const plan = useMemo(() => planPass(spec), [spec]);
  const [current, setCurrent] = useTabState('pass.step', 0);
  // A pass waits at its first step until the reader plays it or steps through it.
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useTabState<Speed>('pass.speed', 1);
  const [loop, setLoop] = useTabState('pass.loop', false);
  const shown = value ?? firstValue(demo, spec);

  const modelTotal = plan.length;
  const modelLast = modelTotal - 1;
  const modelIndex = Math.min(current, modelLast);
  const step = pass.steps[modelIndex];
  const ready = (at: number) => Boolean(pass.steps[at]);

  // Zooming in: a stack of parts, each with its own steps. Empty is the whole network.
  // A changed design starts again from the whole network; a new input keeps the zoom, so
  // the same value can be followed from one input to the next.
  const planKey = plan.map((entry) => entry.id).join('|');
  const [zoomState, setZoomState] = useTabState<{ planKey: string; stack: Zoomed[] }>('pass.zoom', {
    planKey: '',
    stack: [],
  });
  const stack = zoomState.planKey === planKey ? zoomState.stack : [];
  const setStack = (update: (stack: Zoomed[]) => Zoomed[]) =>
    setZoomState((state) => ({
      planKey,
      stack: update(state.planKey === planKey ? state.stack : []),
    }));
  const top = stack[stack.length - 1] ?? null;
  const scope: NetScope = top?.scope ?? MODEL;
  const scopeStep = scope.kind === 'model' ? modelIndex : scope.step;

  // The position a sequence step follows; the last one unless picked.
  const [picked, setPicked] = useTabState<number | null>('pass.position', null);
  const tokens = pass.steps[scopeStep]?.tokens ?? null;
  const positions = pass.steps[scopeStep]?.sequence
    ? (pass.steps[scopeStep]?.output.shape[0] ?? 0)
    : 0;
  const position =
    positions > 0 ? Math.min(picked ?? positions - 1, positions - 1) : Math.max(0, picked ?? 0);

  const lastStep = pass.steps[modelLast];
  const built = useMemo((): { result: NetBuilt | null; error: string | null } => {
    try {
      return {
        result: buildNetScope(scope, {
          spec,
          weights,
          analysis,
          plan,
          steps: pass.steps,
          modelStep: modelIndex,
          position,
          labels: demo.labels ?? null,
          about: demo.about,
        }),
        error: null,
      };
    } catch (error) {
      return { result: null, error: error instanceof Error ? error.message : String(error) };
    }
    // At the whole network, the steps that matter are the ones run so far.
  }, [scope, spec, weights, analysis, plan, pass.steps, modelIndex, position, demo]);

  const scopeTotal = top ? (built.result?.calc.steps.length ?? 0) : modelTotal;
  const last = Math.max(0, scopeTotal - 1);
  const index = top ? Math.min(top.index, last) : modelIndex;
  const keep = top ? netScopeKeep(scope, pass.steps) : null;
  const focus: NetworkFocus | null = keep ? { keep, lit: built.result?.lights[index] ?? [] } : null;

  useEffect(() => {
    if (!active || !playing || !top) return;
    const timer = setTimeout(() => {
      if (index < last) setStack((items) => withIndex(items, index + 1));
      else if (loop) setStack((items) => withIndex(items, 0));
      else setPlaying(false);
    }, BASE_DELAY / speed);
    return () => clearTimeout(timer);
    // setStack only depends on the plan.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, playing, top, index, last, loop, speed]);

  useEffect(() => {
    if (!active || !playing || top) return;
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
  }, [active, playing, top, index, last, speed, loop, pass.steps.length, demo, shown, onValue]);

  const go = (next: number) => {
    const clamped = Math.max(0, Math.min(last, next));
    if (top) setStack((items) => withIndex(items, clamped));
    else setCurrent(clamped);
  };
  /** Opens a part below the one shown, at `at` of its steps. */
  const zoomIn = (target: NetScope, at = 0) => {
    setPlaying(false);
    // From the whole network, the network's own step moves to the layer opened.
    if (!top && target.kind !== 'model') setCurrent(target.step);
    setStack((items) => [...items, { scope: target, index: at }]);
  };
  /** Goes back up to the part at `depth`, 0 being the whole network. */
  const zoomTo = (depth: number) => {
    setPlaying(false);
    setStack((items) => items.slice(0, depth));
  };
  /** The plan step a layer (or part of one) in the 3D view runs, if it has run. */
  const stepOf = (target: NetworkTarget): number | null => {
    const at = plan.findIndex(
      (entry) =>
        entry.layer === target.layer &&
        (target.part === null || entry.part === null || entry.part === target.part),
    );
    return at >= 0 && pass.steps[at] ? at : null;
  };
  /**
   * A click in the 3D view opens what is under the pointer: a layer from the whole
   * network, and one value when the click lands on a painted map.
   */
  const pick = (target: NetworkTarget | null, point: MapPoint | null) => {
    const where = point ?? target;
    if (!where) return;
    const at = stepOf(where);
    if (at === null) return;
    const unit: NetScope | null = point
      ? { kind: 'unit', step: at, pick: { channel: point.map, y: point.y, x: point.x } }
      : null;
    setPlaying(false);
    if (scope.kind === 'model') {
      setCurrent(at);
      setStack(() =>
        unit
          ? [
              { scope: { kind: 'layer', step: at }, index: point!.map },
              { scope: unit, index: 0 },
            ]
          : [{ scope: { kind: 'layer', step: at }, index: 0 }],
      );
      return;
    }
    if (scope.kind === 'layer') {
      if (at === scope.step) {
        if (unit) {
          setStack((items) => [...withIndex(items, point!.map), { scope: unit, index: 0 }]);
        }
        return;
      }
      // The layer it reads from, kept in view beside it: look at that one instead.
      setStack((items) => [
        ...items.slice(0, -1),
        { scope: { kind: 'layer', step: at }, index: point?.map ?? 0 },
        ...(unit ? [{ scope: unit, index: 0 }] : []),
      ]);
      return;
    }
    if (scope.kind === 'unit' && unit) {
      // Another value of the same layer replaces this one; a value it reads opens below it.
      if (at === scope.step)
        setStack((items) => [...items.slice(0, -1), { scope: unit, index: 0 }]);
      else setStack((items) => [...items, { scope: unit, index: 0 }]);
    }
  };
  const trail = [MODEL, ...stack.map((item) => item.scope)].map((entry) =>
    netScopeName(entry, { plan, steps: pass.steps, labels: demo.labels ?? null }),
  );

  const stepBy = (delta: number) => {
    if (!top && delta > 0 && !ready(index + delta)) return;
    setPlaying(false);
    go(index + delta);
  };
  const togglePlay = () => {
    if (!playing && index === last) go(0);
    setPlaying((value) => !value);
  };
  const restart = () => {
    setCurrent(0);
    setPlaying(false);
  };

  const toStart = () => {
    setPlaying(false);
    go(0);
  };
  const keys = useRef({ stepBy, togglePlay, toStart });
  useEffect(() => {
    keys.current = { stepBy, togglePlay, toStart };
  });
  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) =>
      passKeys(event, {
        previous: () => keys.current.stepBy(-1),
        next: () => keys.current.stepBy(1),
        toggle: () => keys.current.togglePlay(),
        start: () => keys.current.toStart(),
      });
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [active]);

  return {
    plan,
    steps: pass.steps,
    shown,
    /** The whole network's step, which the 3D view paints up to. */
    modelIndex,
    /** The step of the part shown: the network's, or the zoomed part's own. */
    index,
    last,
    total: scopeTotal,
    step,
    lastStep,
    scope,
    scopeStep,
    depth: stack.length,
    trail,
    built: built.result,
    buildError: built.error,
    focus,
    tokens,
    position,
    setPosition: setPicked,
    playing,
    setPlaying,
    speed,
    setSpeed,
    loop,
    setLoop,
    go,
    zoomIn,
    zoomTo,
    pick,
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

/** The map or unit a part of the pass is about, when it can be switched off. */
function switchable(player: NetworkPlayer): { stepId: string; unit: number; name: string } | null {
  const { scope, plan, built, index, steps } = player;
  if (scope.kind !== 'unit' && scope.kind !== 'layer') return null;
  const maps = steps[scope.step]?.output.shape.length === 3;
  if (scope.kind === 'unit') {
    const unit = scope.pick.channel;
    return { stepId: plan[scope.step]!.id, unit, name: `${maps ? 'map' : 'unit'} ${unit + 1}` };
  }
  // A layer of maps shows one map per step.
  if (built && built.calc.steps[index]?.title.startsWith('Map '))
    return { stepId: plan[scope.step]!.id, unit: index, name: `map ${index + 1}` };
  return null;
}

interface Props {
  spec: NetworkSpec;
  demo: NetworkDemo;
  pass: PassState;
  player: NetworkPlayer;
  prepared: PreparedResult;
  onValue(value: InputValue): void;
  weightsNote: string | null;
  onToggleUnit(stepId: string, unit: number): void;
  canSilence(stepId: string): boolean;
}

/**
 * The pass written over the 3D view: controls on top, the input and the steps of the part
 * shown down the left, and the calculation of the current step along the bottom.
 */
export function NetworkPassOverlay({
  spec,
  demo,
  pass,
  player,
  prepared,
  onValue,
  weightsNote,
  onToggleUnit,
  canSilence,
}: Props) {
  const { plan, shown, index, last, total, playing, depth, built } = player;
  const list = useRef<HTMLOListElement>(null);

  useEffect(() => {
    list.current?.querySelector('[aria-current="step"]')?.scrollIntoView({ block: 'nearest' });
  }, [index, depth]);

  const top = (
    <div className={overlay.bar}>
      <Transport
        playing={playing}
        ready
        index={index}
        total={total}
        canNext={index < last && (depth > 0 || player.ready(index + 1))}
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
        {pass.running ? `Running step ${pass.steps.length + 1} of ${plan.length}…` : weightsNote}
        {!pass.running && pass.elapsedMs !== null
          ? ` The pass took ${pass.elapsedMs.toLocaleString('en-US')} ms.`
          : ''}
      </p>
    </div>
  );

  const titles = depth
    ? (built?.calc.steps.map((entry) => entry.title) ?? [])
    : plan.map((entry) => entry.title);

  const left = (
    <div className={styles.passRail}>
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
      {depth ? (
        <div className={styles.passTrail}>
          <ZoomTrail names={player.trail} onGo={player.zoomTo} />
        </div>
      ) : null}
      <ol ref={list} className={styles.steps} aria-label="Steps">
        {depth && !built ? <li className={styles.passReading}>Working out the numbers…</li> : null}
        {titles.map((title, at) => {
          const done = depth ? true : Boolean(pass.steps[at]);
          const ran = pass.steps[at];
          return (
            <li key={at}>
              <button
                type="button"
                className={styles.stepItem}
                aria-current={at === index ? 'step' : undefined}
                data-done={done || undefined}
                data-passed={at < index || undefined}
                data-playing={(playing && at === index) || undefined}
                disabled={!done}
                onClick={() => {
                  player.setPlaying(false);
                  player.go(at);
                }}
              >
                <span className={styles.stepMark}>
                  <span>{at + 1}</span>
                </span>
                <span className={styles.stepText}>
                  <span className={styles.stepTitle}>{title}</span>
                  {depth ? null : (
                    <span className={styles.stepShape}>
                      {ran ? ran.output.shape.join(' × ') : pass.running ? 'running…' : '—'}
                      {ran?.skipped ? ' · skipped' : ''}
                      {ran?.silenced.length ? ` · ${ran.silenced.length} off` : ''}
                    </span>
                  )}
                </span>
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );

  const off = switchable(player);
  const offable = off && canSilence(off.stepId) ? off : null;
  const isOff = offable
    ? (pass.steps[player.scopeStep]?.silenced.includes(offable.unit) ?? false)
    : false;
  const tokens = player.tokens;
  const right =
    pass.steps.length > 0 ? (
      <CalcCard
        title={player.trail[player.trail.length - 1] ?? 'Network'}
        subtitle={
          <div className={styles.calcPick}>
            {tokens && tokens.length > 1 ? (
              <label>
                Position
                <select
                  value={player.position}
                  aria-label="Position to follow"
                  onChange={(event) => player.setPosition(Number(event.target.value))}
                >
                  {tokens.map((token, at) => (
                    <option key={at} value={at}>
                      {at + 1}. {token}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
            {offable ? (
              <button
                type="button"
                className={styles.calcToggle}
                aria-pressed={isOff}
                onClick={() => onToggleUnit(offable.stepId, offable.unit)}
              >
                <PowerOff size={12} strokeWidth={1.8} />
                {isOff ? `Switch ${offable.name} back on` : `Switch off ${offable.name}`}
              </button>
            ) : null}
            <span>Click a step to see why it is done. Underlined numbers open their sums.</span>
          </div>
        }
        error={player.buildError}
      >
        {built ? (
          <PlainCalcView
            calc={built.calc}
            current={index}
            onStep={(at) => {
              player.setPlaying(false);
              player.go(at);
            }}
            onOpen={(target) => player.zoomIn(target)}
          />
        ) : (
          <p className={styles.passReading}>
            {player.buildError ? '' : 'This step has not run yet.'}
          </p>
        )}
      </CalcCard>
    ) : null;

  return <PassLayout kind="network" stepsWidth={232} top={top} steps={left} calc={right} />;
}
