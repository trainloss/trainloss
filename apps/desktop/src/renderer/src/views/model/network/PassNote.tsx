import type {
  NetworkAnalysis,
  NetworkDemo,
  NetworkSpec,
  NetworkWeights,
  PassStep,
  Tensor,
} from '@trainloss/models';
import { PowerOff } from 'lucide-react';
import { useMemo, useRef, useState, type ReactNode } from 'react';
import { CalcPanel } from '../calc/CalcPanel';
import { useKeepInView } from '../calc/keepInView';
import { layerKind } from '../network-describe';
import styles from '../SceneNote.module.css';
import { formatValue } from './colors';
import { explainStep } from './explain';
import type { NetworkPlayer, PreparedResult } from './PassView';
import { unitCalc, type UnitPick } from './unit-calc';
import type { PassState } from './usePass';
import { ImageCanvas, MapGrid, SequenceHeat, VectorView } from './viz';

const SHOWN_MAPS = 12;
const SHOWN_PREDICTIONS = 5;

function isImage(tensor: Tensor): boolean {
  return tensor.shape.length === 3 && tensor.shape[0] === 3;
}

/** Size of each map so a row of `count` maps fits the width. */
function mapSize(count: number, width: number, height: number): number {
  const columns = Math.ceil(Math.sqrt(Math.max(1, count) * 1.6));
  return Math.max(28, Math.min(height, Math.floor(width / columns) - 6));
}

/** Whether a pick points at a value of this step's output. */
function fits(step: PassStep, pick: UnitPick): boolean {
  const shape = step.output.shape;
  if (shape.length === 3)
    return pick.channel < shape[0]! && pick.y < shape[1]! && pick.x < shape[2]!;
  if (shape.length === 2) return pick.y < shape[0]! && pick.channel < shape[1]!;
  return pick.channel < step.output.data.length;
}

function samePick(a: UnitPick, b: UnitPick): boolean {
  return a.channel === b.channel && a.y === b.y && a.x === b.x;
}

/** The largest value in a row of a sequence's output. */
function best(step: PassStep, row: number): number {
  const width = step.output.shape[1]!;
  let top = 0;
  for (let i = 1; i < width; i += 1)
    if (step.output.data[row * width + i]! > step.output.data[row * width + top]!) top = i;
  return top;
}

interface Props {
  spec: NetworkSpec;
  analysis: NetworkAnalysis;
  demo: NetworkDemo;
  weights: NetworkWeights;
  pass: PassState;
  player: NetworkPlayer;
  prepared: PreparedResult;
  onToggleUnit(stepId: string, unit: number): void;
  canSilence(stepId: string): boolean;
}

/**
 * What a network's pass is doing at its current step, written in the 3D view above that
 * layer: the step's output, whose maps and units open their calculation beside it.
 */
export function NetworkPassNote({
  spec,
  analysis,
  demo,
  weights,
  pass,
  player,
  prepared,
  onToggleUnit,
  canSilence,
}: Props): ReactNode {
  const { index, last, total, step, inside } = player;
  const [ablating, setAblating] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const pick = step && inside.target && fits(step, inside.target) ? inside.target : null;
  const lastStep = index === last;
  const labels = lastStep ? demo.labels : null;

  const calc = useMemo(() => {
    if (!step || !pick || !inside.open) return null;
    try {
      return unitCalc(spec, step, weights, pick, labels);
    } catch (error) {
      return {
        title: 'This value',
        lines: [],
        error: error instanceof Error ? error.message : String(error),
      };
    }
  }, [spec, step, weights, pick, inside.open, labels]);
  useKeepInView(root, calc !== null);

  if (!step) {
    return (
      <div className={styles.note}>
        <p className={styles.eyebrow}>
          Step {index + 1} of {total}
        </p>
        <h3 className={styles.title}>{player.plan[index]?.title ?? 'The pass'}</h3>
        {prepared.error || pass.error ? (
          <p className={styles.error}>{prepared.error ?? pass.error}</p>
        ) : (
          <p className={styles.explain}>
            {pass.running
              ? `Running step ${pass.steps.length + 1} of ${total}…`
              : 'Waiting for an input.'}
          </p>
        )}
      </div>
    );
  }

  const entry = analysis.layers[step.layer]!;
  const silence = canSilence(step.id);
  const switching = ablating && silence;
  const choose = (target: UnitPick) => {
    if (switching) {
      onToggleUnit(step.id, target.channel);
      return;
    }
    player.setPlaying(false);
    const again = inside.open && pick !== null && samePick(pick, target);
    player.setInside({ open: !again, target });
  };
  const pickable = step.input !== null;
  const output = step.output;
  const layer = spec.layers[step.layer];
  const dense = layer?.kind === 'dense' ? layer : null;
  const ranked =
    lastStep && dense && !step.sequence && dense.activation !== 'threshold'
      ? Array.from(output.data.keys())
          .sort((a, b) =>
            dense.activation === 'rbf'
              ? output.data[a]! - output.data[b]!
              : output.data[b]! - output.data[a]!,
          )
          .slice(0, SHOWN_PREDICTIONS)
      : null;

  let view: ReactNode;
  let hint: string | null = pickable ? 'Click a unit to see how its value is calculated.' : null;
  if (index === 0 && isImage(output)) {
    view = <ImageCanvas tensor={output} size={112} />;
  } else if (output.shape.length === 3) {
    const channels = output.shape[0]!;
    view = (
      <MapGrid
        tensor={output}
        limit={SHOWN_MAPS}
        size={mapSize(Math.min(channels, SHOWN_MAPS), calc ? 300 : 460, 56)}
        selected={pick?.channel ?? null}
        silenced={step.silenced}
        mark={pick && !switching ? pick : null}
        onPick={pickable ? (channel, x, y) => choose({ channel, y, x }) : undefined}
      />
    );
    if (pickable) hint = 'Click a place on a map to see how its value is calculated.';
  } else if (output.shape.length === 2) {
    view = (
      <SequenceHeat
        tensor={output}
        tokens={step.tokens}
        columns={96}
        selected={pick?.y ?? null}
        onPick={
          pickable
            ? (row) =>
                choose({
                  channel: dense?.activation === 'softmax' ? best(step, row) : (pick?.channel ?? 0),
                  y: row,
                  x: 0,
                })
            : undefined
        }
      />
    );
    if (pickable) hint = 'Click a word to see how its numbers are calculated.';
  } else if (ranked) {
    const top = ranked[0]!;
    const largest = Math.max(...ranked.map((unit) => Math.abs(output.data[unit]!)), 1e-9);
    const distance = dense?.activation === 'rbf';
    view = (
      <div className={styles.bars} role="group" aria-label="The network’s answer">
        {ranked.map((unit) => {
          const value = output.data[unit]!;
          const share = distance
            ? 1 - Math.abs(value) / (largest * 1.05)
            : Math.abs(value) / largest;
          return (
            <PredictionRow
              key={unit}
              label={labels?.[unit] ?? `Unit ${unit + 1}`}
              share={share}
              value={
                dense?.activation === 'softmax'
                  ? `${(value * 100).toFixed(1)}%`
                  : distance
                    ? `distance ${formatValue(value)}`
                    : formatValue(value)
              }
              strong={unit === top}
              pressed={inside.open && pick?.channel === unit}
              onClick={() => choose({ channel: unit, y: 0, x: 0 })}
            />
          );
        })}
      </div>
    );
    hint = 'Click a score to see how it is calculated.';
  } else {
    view = (
      <VectorView
        values={output.data}
        labels={labels}
        selected={pick?.channel ?? null}
        silenced={step.silenced}
        barLimit={64}
        maxWidth={calc ? 300 : 420}
        onPick={pickable ? (unit) => choose({ channel: unit, y: 0, x: 0 }) : undefined}
      />
    );
  }
  if (switching) hint = 'Click maps or units to switch them off or on.';

  const gates = step.gates;
  const row =
    pick && gates && output.shape.length === 2
      ? output.data.subarray(pick.y * output.shape[1]!, (pick.y + 1) * output.shape[1]!)
      : null;

  return (
    <div ref={root} className={styles.note} aria-live="polite" data-calc={calc ? true : undefined}>
      <p className={styles.eyebrow}>
        Step {index + 1} of {total} · {layerKind(entry)}
        {step.skipped ? ' · skipped' : ''}
        {step.silenced.length ? ` · ${step.silenced.length} switched off` : ''}
      </p>
      <h3 className={styles.title}>{step.title}</h3>
      {calc ? null : (
        <p className={styles.explain}>{index === 0 ? demo.about : explainStep(step, entry)}</p>
      )}
      <div className={styles.figure}>{view}</div>
      <div className={styles.footer}>
        {hint ? <p className={styles.hint}>{hint}</p> : null}
        {silence ? (
          <button
            type="button"
            className={styles.toggle}
            aria-pressed={ablating}
            title="Click maps or units to switch them off or on"
            onClick={() => setAblating((value) => !value)}
          >
            <PowerOff size={12} strokeWidth={1.8} />
            Switch off units
          </button>
        ) : null}
      </div>
      {prepared.error ? <p className={styles.error}>{prepared.error}</p> : null}
      {pass.error ? <p className={styles.error}>{pass.error}</p> : null}
      {calc ? (
        <div className={styles.calc}>
          <CalcPanel
            title={calc.title}
            subtitle={step.title}
            lines={calc.lines}
            onClose={() => player.setInside({ open: false, target: inside.target })}
          >
            {'error' in calc && calc.error ? <p className={styles.error}>{calc.error}</p> : null}
            {row && gates ? (
              <div className={styles.figure}>
                <p className={styles.hint}>
                  Click another {gates.cell === 'lstm' ? 'cell' : 'unit'} of “
                  {step.tokens?.[pick!.y] ?? pick!.y + 1}”:
                </p>
                <VectorView
                  values={row.subarray(0, gates.units)}
                  selected={pick!.channel}
                  barLimit={64}
                  maxWidth={380}
                  onPick={(unit) => choose({ channel: unit, y: pick!.y, x: 0 })}
                />
              </div>
            ) : null}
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
  strong,
  pressed,
  onClick,
}: {
  label: string;
  share: number;
  value: string;
  strong: boolean;
  pressed: boolean;
  onClick(): void;
}) {
  return (
    <>
      <span className={styles.barLabel} data-strong={strong || undefined}>
        {label}
      </span>
      <span className={styles.bar}>
        <span style={{ width: `${Math.max(0, Math.min(1, share)) * 100}%` }} />
      </span>
      <button
        type="button"
        className={styles.chip}
        aria-pressed={pressed}
        title="Show how this score is calculated"
        onClick={onClick}
      >
        <span className={styles.chipValue}>{value}</span>
      </button>
    </>
  );
}
