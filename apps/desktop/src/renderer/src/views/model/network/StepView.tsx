import { formatShape, type LayerAnalysis, type PassStep, type Tensor } from '@trainloss/models';
import { ArrowRight, Microscope, PowerOff } from 'lucide-react';
import { useState, type MouseEvent } from 'react';
import { count } from '../../../lib/format';
import { layerKind } from '../network-describe';
import { absMax, formatValue, range } from './colors';
import { explainStep } from './explain';
import styles from './Network.module.css';
import {
  AttentionMatrix,
  ImageCanvas,
  MapGrid,
  ScaleKey,
  ScoreBars,
  SequenceHeat,
  VectorView,
} from './viz';

/** Where in a step's output the reader clicked. */
export interface UnitTarget {
  channel: number;
  /** Row and column within a map, or the position in a sequence. */
  y: number;
  x: number;
}

export function isImage(tensor: Tensor | null): boolean {
  return tensor?.shape.length === 3 && tensor.shape[0] === 3;
}

/** Size of each map so a grid of `count` maps fits the space. */
export function mapSize(count: number, width: number, height: number): number {
  const area = Math.max(1, count);
  const columns = Math.ceil(Math.sqrt(area * 1.6));
  return Math.max(28, Math.min(height, Math.floor(width / columns) - 6));
}

function TensorView({
  tensor,
  tokens,
  role,
  silenced,
  onPick,
  image,
  labels,
}: {
  tensor: Tensor;
  tokens: string[] | null;
  role: 'input' | 'output';
  silenced?: readonly number[];
  onPick?(target: UnitTarget, event: MouseEvent): void;
  image: boolean;
  labels?: readonly string[] | null;
}) {
  if (image) return <ImageCanvas tensor={tensor} size={role === 'input' ? 180 : 220} />;
  if (tensor.shape.length === 3) {
    const channels = tensor.shape[0]!;
    const limit = role === 'input' ? 16 : 32;
    return (
      <MapGrid
        tensor={tensor}
        limit={limit}
        size={mapSize(
          Math.min(channels, limit),
          role === 'input' ? 250 : 420,
          role === 'input' ? 120 : 150,
        )}
        silenced={silenced}
        onPick={onPick ? (channel, x, y, event) => onPick({ channel, x, y }, event) : undefined}
      />
    );
  }
  if (tensor.shape.length === 2) {
    return (
      <SequenceHeat
        tensor={tensor}
        tokens={tokens}
        onPick={
          onPick ? (row) => onPick({ channel: 0, y: row, x: 0 }, {} as MouseEvent) : undefined
        }
      />
    );
  }
  return (
    <VectorView
      values={tensor.data}
      labels={labels}
      silenced={silenced}
      onPick={onPick ? (index, event) => onPick({ channel: index, y: 0, x: 0 }, event) : undefined}
    />
  );
}

function Stats({ tensor }: { tensor: Tensor }) {
  const [low, high] = range(tensor.data);
  let zeros = 0;
  let sum = 0;
  for (const value of tensor.data) {
    if (value === 0) zeros += 1;
    sum += value;
  }
  return (
    <dl className={styles.stats}>
      <div>
        <dt>Shape</dt>
        <dd>{formatShape(tensor.shape)}</dd>
      </div>
      <div>
        <dt>Values</dt>
        <dd>{count(tensor.data.length)}</dd>
      </div>
      <div>
        <dt>Range</dt>
        <dd>
          {formatValue(low)} to {formatValue(high)}
        </dd>
      </div>
      <div>
        <dt>Mean</dt>
        <dd>{formatValue(sum / tensor.data.length)}</dd>
      </div>
      <div>
        <dt>Zeros</dt>
        <dd>{Math.round((zeros / tensor.data.length) * 100)}%</dd>
      </div>
    </dl>
  );
}

/** The network's answer at the last step. */
export function Prediction({
  step,
  labels,
  entry,
  ids,
}: {
  step: PassStep;
  labels: readonly string[] | null;
  entry: LayerAnalysis;
  /** Word IDs the decoder read, to look up the probability of each true next word. */
  ids: readonly number[] | null;
}) {
  const layer = entry.layer;
  if (layer.kind !== 'dense') return null;
  if (step.sequence) {
    const width = step.output.shape[1]!;
    const tokens = step.tokens ?? [];
    return (
      <div className={styles.prediction}>
        <h4>Next-word probabilities</h4>
        <p className={styles.muted}>
          At each position the decoder scores all {count(width)} words in its vocabulary for the
          word that comes next. An untrained model gives each about 1 / {count(width)}.
        </p>
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">Reads</th>
              <th scope="col">Should predict</th>
              <th scope="col">Probability it gives</th>
              <th scope="col">Its top choice</th>
            </tr>
          </thead>
          <tbody>
            {tokens.map((token, position) => {
              const row = step.output.data.subarray(position * width, (position + 1) * width);
              let best = 0;
              for (let i = 1; i < width; i += 1) if (row[i]! > row[best]!) best = i;
              const next = tokens[position + 1];
              // The word after the last one is the end-of-sentence token, ID 2.
              const nextId = ids ? (ids[position + 1] ?? 2) : null;
              return (
                <tr key={position}>
                  <td>{token}</td>
                  <td>{next ?? '</s>'}</td>
                  <td>{nextId === null ? '—' : `${(row[nextId]! * 100).toFixed(4)}%`}</td>
                  <td>
                    word #{best} · {(row[best]! * 100).toFixed(3)}%
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    );
  }
  const values = step.output.data;
  const order = Array.from(values.keys());
  const distance = layer.activation === 'rbf';
  const threshold = layer.activation === 'threshold';
  if (distance) order.sort((a, b) => values[a]! - values[b]!);
  else order.sort((a, b) => values[b]! - values[a]!);
  const top = order.slice(0, Math.min(10, values.length));
  const best = top[0]!;
  const name = (index: number) => labels?.[index] ?? `Unit ${index + 1}`;
  const largest = Math.max(...top.map((index) => Math.abs(values[index]!)), 1e-9);
  const fired = threshold ? order.filter((index) => values[index]! > 0) : [];
  return (
    <div className={styles.prediction}>
      <h4>
        {threshold
          ? fired.length
            ? `Fired: ${fired.map(name).join(', ')}`
            : 'No response unit fired'
          : `Answer: ${name(best)}`}
      </h4>
      {threshold ? null : (
        <ScoreBars
          items={top.map((index) => ({
            label: name(index),
            value: values[index]!,
            share: distance
              ? 1 - Math.abs(values[index]!) / (largest * 1.05)
              : Math.abs(values[index]!) / largest,
            highlight: index === best,
          }))}
          format={(value) =>
            layer.activation === 'softmax'
              ? `${(value * 100).toFixed(1)}%`
              : distance
                ? `distance ${formatValue(value)}`
                : formatValue(value)
          }
        />
      )}
    </div>
  );
}

interface Props {
  step: PassStep;
  index: number;
  total: number;
  entry: LayerAnalysis;
  labels: readonly string[] | null;
  ids: readonly number[] | null;
  last: boolean;
  onInside(target: UnitTarget | null): void;
  onToggleUnit(unit: number): void;
  canSilence: boolean;
}

/** One step of the pass: what went in, what came out and what the step did. */
export function StepView({
  step,
  index,
  total,
  entry,
  labels,
  ids,
  last,
  onInside,
  onToggleUnit,
  canSilence,
}: Props) {
  const [ablating, setAblating] = useState(false);
  const pick = (target: UnitTarget) => {
    if (ablating) onToggleUnit(target.channel);
    else onInside(target);
  };
  const attention = step.attention[0];
  return (
    <article className={styles.step} key={step.id}>
      <header className={styles.stepHeader}>
        <div>
          <p className={styles.eyebrow}>
            Step {index + 1} of {total} · {layerKind(entry)}
            {step.skipped ? ' · skipped' : ''}
            {step.silenced.length ? ` · ${step.silenced.length} switched off` : ''}
          </p>
          <h3>{step.title}</h3>
        </div>
        <div className={styles.stepActions}>
          {canSilence ? (
            <button
              type="button"
              className={styles.toggle}
              aria-pressed={ablating}
              title="Click maps or units to switch them off or on"
              onClick={() => setAblating((value) => !value)}
            >
              <PowerOff size={13} strokeWidth={1.8} />
              Switch off units
            </button>
          ) : null}
          <button type="button" className={styles.primary} onClick={() => onInside(null)}>
            <Microscope size={14} strokeWidth={1.8} />
            Inside this step
          </button>
        </div>
      </header>
      <p className={styles.explain}>{explainStep(step, entry)}</p>

      <div className={styles.flow}>
        {step.input ? (
          <>
            <figure className={styles.side}>
              <figcaption>In · {formatShape(step.input.shape)}</figcaption>
              <TensorView
                tensor={step.input}
                tokens={step.tokens}
                role="input"
                image={isImage(step.input)}
              />
            </figure>
            <div className={styles.arrow} aria-hidden="true">
              <ArrowRight size={22} strokeWidth={1.4} />
            </div>
          </>
        ) : null}
        <figure className={styles.side} data-output>
          <figcaption>
            {step.input ? 'Out' : 'Input'} · {formatShape(step.output.shape)}
            {ablating ? ' · click to switch off' : ' · click a unit to see its calculation'}
          </figcaption>
          <TensorView
            tensor={step.output}
            tokens={step.tokens}
            role="output"
            image={isImage(step.output) && index === 0}
            silenced={step.silenced}
            labels={last ? labels : null}
            onPick={(target) => pick(target)}
          />
          {!isImage(step.output) || index !== 0 ? (
            <ScaleKey scale={absMax(step.output.data)} />
          ) : null}
        </figure>
      </div>

      {attention ? (
        <section className={styles.subsection}>
          <h4>
            {attention.label}, head 1 of {attention.heads}
          </h4>
          <AttentionMatrix
            values={attention.values.subarray(0, attention.queries.length * attention.keys.length)}
            queries={attention.queries}
            keys={attention.keys}
            size={Math.min(300, attention.keys.length * 40)}
          />
        </section>
      ) : null}

      {last ? <Prediction step={step} labels={labels} entry={entry} ids={ids} /> : null}
      <Stats tensor={step.output} />
    </article>
  );
}
