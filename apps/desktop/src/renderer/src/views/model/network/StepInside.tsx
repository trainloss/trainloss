import {
  formatShape,
  moduleNames,
  type ConvLayer,
  type LayerAnalysis,
  type NetworkSpec,
  type NetworkWeights,
  type PassStep,
  type Tensor,
} from '@trainloss/models';
import { ArrowLeft } from 'lucide-react';
import { useMemo, useState, type ReactNode } from 'react';
import { count } from '../../../lib/format';
import { layerKind } from '../network-describe';
import {
  activationFormula,
  convUnit,
  denseUnit,
  normUnit,
  poolUnit,
  softmaxRows,
  topTerms,
  type Term,
  type WeightedSum,
} from './calc';
import { absMax, formatValue } from './colors';
import styles from './Network.module.css';
import { isImage, mapSize, type UnitTarget } from './StepView';
import {
  AttentionMatrix,
  ImageCanvas,
  MapCanvas,
  MapGrid,
  ScaleKey,
  SequenceHeat,
  VectorView,
} from './viz';

const SHOWN_TERMS = 12;

function Equals({ label, value, strong }: { label: string; value: number; strong?: boolean }) {
  return (
    <div className={styles.equation} data-strong={strong || undefined}>
      <span>{label}</span>
      <span>{formatValue(value)}</span>
    </div>
  );
}

/** A weighted sum written out: the largest products, the rest, the bias and activation. */
function SumTable({
  result,
  recorded,
  distance,
}: {
  result: WeightedSum;
  recorded: number | null;
  distance?: boolean;
}) {
  const { shown, rest, restCount } = topTerms(result.terms, SHOWN_TERMS);
  const largest = Math.max(...shown.map((term) => Math.abs(term.product)), 1e-12);
  const formula = activationFormula(result.activation);
  return (
    <div className={styles.calculation}>
      <table className={styles.table}>
        <thead>
          <tr>
            <th scope="col">Input</th>
            <th scope="col">Value</th>
            <th scope="col">{distance ? 'Pattern' : 'Weight'}</th>
            <th scope="col">{distance ? '(x − c)²' : 'Product'}</th>
            <th scope="col" aria-label="Size" />
          </tr>
        </thead>
        <tbody>
          {shown.map((term: Term, index) => (
            <tr key={index}>
              <td>{term.place}</td>
              <td>{formatValue(term.input)}</td>
              <td>{formatValue(term.weight)}</td>
              <td>{formatValue(term.product)}</td>
              <td className={styles.contribution}>
                <span
                  data-negative={term.product < 0 || undefined}
                  style={{ width: `${(Math.abs(term.product) / largest) * 100}%` }}
                />
              </td>
            </tr>
          ))}
          {restCount ? (
            <tr className={styles.rest}>
              <td colSpan={3}>The other {count(restCount)} products</td>
              <td>{formatValue(rest)}</td>
              <td />
            </tr>
          ) : null}
        </tbody>
      </table>
      <div className={styles.equations}>
        <Equals
          label={`Sum of ${count(result.terms.length)} ${distance ? 'squared differences' : 'products'}`}
          value={result.sum}
        />
        {result.bias !== null ? <Equals label="+ bias" value={result.bias} /> : null}
        {result.bias !== null ? <Equals label="= z" value={result.z} /> : null}
        {formula && result.activation !== 'softmax' && result.activation !== 'rbf' ? (
          <Equals label={formula} value={result.output} strong />
        ) : (
          <Equals label="Output" value={result.output} strong />
        )}
        {recorded !== null ? (
          <p className={styles.check}>
            The pass recorded {formatValue(recorded)} for this unit
            {Math.abs(recorded - result.output) <= 1e-3 * Math.max(1, Math.abs(recorded))
              ? ', the same value.'
              : '.'}
          </p>
        ) : null}
      </div>
    </div>
  );
}

function ConvInside({
  spec,
  step,
  weights,
  target,
  onTarget,
}: {
  spec: NetworkSpec;
  step: PassStep;
  weights: NetworkWeights;
  target: UnitTarget;
  onTarget(target: UnitTarget): void;
}) {
  const result = useMemo(
    () => convUnit(spec, step, weights, target.channel, target.y, target.x),
    [spec, step, weights, target],
  );
  const [channels, height, width] = step.input!.shape as [number, number, number];
  const [, outHeight, outWidth] = step.output.shape as [number, number, number];
  const plane = height * width;
  const layer = spec.layers[step.layer] as ConvLayer;
  // The output unit whose window is centered nearest a clicked input pixel.
  const windowAt = (x: number, y: number) => {
    const stride = layer.stride ?? 1;
    const offset = (layer.padding ?? 0) - (result.kernel - 1) / 2;
    const unit = (value: number, size: number) =>
      Math.min(size - 1, Math.max(0, Math.round((value + offset) / stride)));
    return { x: unit(x, outWidth), y: unit(y, outHeight) };
  };
  const kernelScale = absMax(result.weights);
  const box = {
    x: result.window.x,
    y: result.window.y,
    width: result.kernel,
    height: result.kernel,
  };
  const inputScale = absMax(step.input!.data);
  const shownMaps = result.maps.slice(0, 12);
  return (
    <>
      <p className={styles.explain}>
        Filter {target.channel + 1} at row {target.y + 1}, column {target.x + 1}: its{' '}
        {result.kernel} × {result.kernel} window covers the boxed pixels of the {result.maps.length}{' '}
        {result.maps.length === 1 ? 'map' : 'maps'} it reads. Each pixel is multiplied by the weight
        in the same place and everything is added up. Click any map below to move the window.
      </p>
      <div className={styles.insideRow}>
        <figure className={styles.side}>
          <figcaption>Maps the filter reads · window boxed</figcaption>
          <div className={styles.grid}>
            {shownMaps.map((channel) => (
              <figure key={channel} className={styles.cell}>
                {isImage(step.input) ? (
                  <ImageCanvas
                    tensor={step.input!}
                    size={150}
                    highlight={box}
                    onPick={(x, y) => onTarget({ ...target, ...windowAt(x, y) })}
                  />
                ) : (
                  <MapCanvas
                    values={step.input!.data.subarray(channel * plane, (channel + 1) * plane)}
                    width={width}
                    height={height}
                    scale={inputScale}
                    size={mapSize(shownMaps.length, 360, 150)}
                    highlight={box}
                    label={`Input map ${channel + 1}`}
                    onPick={(x, y) => onTarget({ ...target, ...windowAt(x, y) })}
                  />
                )}
                <figcaption>map {channel + 1}</figcaption>
              </figure>
            ))}
          </div>
          {result.maps.length > shownMaps.length ? (
            <p className={styles.more}>and {result.maps.length - shownMaps.length} more maps</p>
          ) : null}
          {channels === 3 && isImage(step.input) ? (
            <p className={styles.muted}>Red, green and blue each have their own kernel.</p>
          ) : null}
        </figure>
        <figure className={styles.side}>
          <figcaption>Filter {target.channel + 1} weights</figcaption>
          <div className={styles.grid}>
            {result.maps.slice(0, 12).map((channel, local) => {
              const kernel = result.weights.subarray(
                local * result.kernel ** 2,
                (local + 1) * result.kernel ** 2,
              );
              return (
                <figure key={channel} className={styles.cell}>
                  {result.kernel <= 5 ? (
                    <div
                      className={styles.kernel}
                      style={{ gridTemplateColumns: `repeat(${result.kernel}, 1fr)` }}
                    >
                      {Array.from(kernel, (value, index) => (
                        <span key={index} style={{ background: heat(value, kernelScale) }}>
                          {formatValue(value)}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <MapCanvas
                      values={kernel}
                      width={result.kernel}
                      height={result.kernel}
                      scale={kernelScale}
                      size={96}
                    />
                  )}
                  <figcaption>for map {channel + 1}</figcaption>
                </figure>
              );
            })}
          </div>
          <ScaleKey scale={kernelScale} label="Weights" />
        </figure>
        <figure className={styles.side}>
          <figcaption>Output map {target.channel + 1} · click to pick a unit</figcaption>
          <MapCanvas
            values={step.output.data.subarray(
              target.channel * outHeight * outWidth,
              (target.channel + 1) * outHeight * outWidth,
            )}
            width={outWidth}
            height={outHeight}
            scale={absMax(step.output.data)}
            size={200}
            mark={{ x: target.x, y: target.y }}
            onPick={(x, y) => onTarget({ ...target, x, y })}
          />
          <label className={styles.picker}>
            Filter
            <input
              type="number"
              min={1}
              max={step.output.shape[0]}
              value={target.channel + 1}
              onChange={(event) =>
                onTarget({
                  ...target,
                  channel: Math.min(
                    step.output.shape[0]! - 1,
                    Math.max(0, Number(event.target.value) - 1),
                  ),
                })
              }
            />
          </label>
        </figure>
      </div>
      <SumTable
        result={result}
        recorded={step.output.data[(target.channel * outHeight + target.y) * outWidth + target.x]!}
      />
    </>
  );
}

function heat(value: number, scale: number): string {
  const t = scale ? Math.max(-1, Math.min(1, value / scale)) : 0;
  return t >= 0
    ? `rgba(111, 211, 255, ${0.15 + 0.7 * t})`
    : `rgba(255, 138, 92, ${0.15 + 0.7 * -t})`;
}

function PoolInside({
  spec,
  step,
  weights,
  target,
  onTarget,
}: {
  spec: NetworkSpec;
  step: PassStep;
  weights: NetworkWeights;
  target: UnitTarget;
  onTarget(target: UnitTarget): void;
}) {
  const result = useMemo(
    () => poolUnit(spec, step, weights, target.channel, target.y, target.x),
    [spec, step, weights, target],
  );
  const [, height, width] = step.input!.shape as [number, number, number];
  const [, outHeight, outWidth] = step.output.shape as [number, number, number];
  const scale = absMax(step.input!.data);
  const best =
    result.op === 'max'
      ? Math.max(...result.values.filter((entry) => entry.inside).map((entry) => entry.value))
      : null;
  const words = { max: 'the largest', average: 'the average', subsample: 'the sum' }[result.op];
  return (
    <>
      <p className={styles.explain}>
        Map {target.channel + 1}, unit at row {target.y + 1}, column {target.x + 1}: the{' '}
        {result.size} × {result.size} window keeps {words} of its values.
      </p>
      <div className={styles.insideRow}>
        <figure className={styles.side}>
          <figcaption>Input map {target.channel + 1}</figcaption>
          <MapCanvas
            values={step.input!.data.subarray(
              target.channel * height * width,
              (target.channel + 1) * height * width,
            )}
            width={width}
            height={height}
            scale={scale}
            size={220}
            highlight={{
              x: result.window.x,
              y: result.window.y,
              width: result.size,
              height: result.size,
            }}
          />
        </figure>
        <figure className={styles.side}>
          <figcaption>The window</figcaption>
          <div
            className={styles.kernel}
            style={{ gridTemplateColumns: `repeat(${result.size}, 1fr)` }}
          >
            {result.values.map((entry, index) => (
              <span
                key={index}
                data-best={(best !== null && entry.inside && entry.value === best) || undefined}
                style={{ background: heat(entry.value, scale) }}
              >
                {entry.inside ? formatValue(entry.value) : 'pad'}
              </span>
            ))}
          </div>
        </figure>
        <figure className={styles.side}>
          <figcaption>Output map {target.channel + 1} · click to pick a unit</figcaption>
          <MapCanvas
            values={step.output.data.subarray(
              target.channel * outHeight * outWidth,
              (target.channel + 1) * outHeight * outWidth,
            )}
            width={outWidth}
            height={outHeight}
            scale={absMax(step.output.data)}
            size={200}
            mark={{ x: target.x, y: target.y }}
            onPick={(x, y) => onTarget({ ...target, x, y })}
          />
        </figure>
      </div>
      <div className={styles.equations}>
        <Equals
          label={
            result.op === 'max'
              ? 'Largest value'
              : result.op === 'average'
                ? `Sum ÷ ${result.size ** 2}`
                : 'Sum of the window'
          }
          value={result.result}
        />
        {result.coef !== null ? <Equals label="× coefficient" value={result.coef} /> : null}
        {result.bias !== null ? <Equals label="+ bias" value={result.bias} /> : null}
        <Equals
          label={activationFormula(result.activation) ?? 'Output'}
          value={result.output}
          strong
        />
      </div>
    </>
  );
}

function DenseInside({
  spec,
  step,
  weights,
  target,
  labels,
  onTarget,
}: {
  spec: NetworkSpec;
  step: PassStep;
  weights: NetworkWeights;
  target: UnitTarget;
  labels: readonly string[] | null;
  onTarget(target: UnitTarget): void;
}) {
  const position = step.sequence ? target.y : 0;
  const unit = target.channel;
  const result = useMemo(
    () => denseUnit(spec, step, weights, unit, position),
    [spec, step, weights, unit, position],
  );
  const layer = spec.layers[step.layer]!;
  const units = step.sequence ? step.output.shape[1]! : step.output.data.length;
  const input = step.input!;
  const rowAsMaps: Tensor | null =
    input.shape.length === 3 && !step.sequence ? { shape: input.shape, data: result.row } : null;
  const outputRow = step.sequence
    ? step.output.data.subarray(position * units, (position + 1) * units)
    : step.output.data;
  const name = labels?.[unit] ?? `Unit ${unit + 1}`;
  const softmax = layer.kind === 'dense' && layer.activation === 'softmax';
  return (
    <>
      <p className={styles.explain}>
        {name}
        {step.sequence ? ` at “${step.tokens?.[position] ?? position + 1}”` : ''}:{' '}
        {result.distance
          ? 'the squared distance between the input and this class’s stored pattern, added up over every input.'
          : `every input is multiplied by this unit’s weight for it and the products are added up.`}
      </p>
      <div className={styles.insideRow}>
        <figure className={styles.side}>
          <figcaption>Units · click one</figcaption>
          {units <= 4096 ? (
            <VectorView
              values={outputRow}
              labels={labels}
              selected={unit}
              onPick={(index) => onTarget({ ...target, channel: index })}
            />
          ) : (
            <p className={styles.muted}>{count(units)} units: pick one by number.</p>
          )}
          <label className={styles.picker}>
            Unit
            <input
              type="number"
              min={1}
              max={units}
              value={unit + 1}
              onChange={(event) =>
                onTarget({
                  ...target,
                  channel: Math.min(units - 1, Math.max(0, Number(event.target.value) - 1)),
                })
              }
            />
          </label>
        </figure>
        <figure className={styles.side}>
          <figcaption>
            {name} {result.distance ? 'pattern' : 'weights'}
            {rowAsMaps ? ', laid out like the maps they read' : ''}
          </figcaption>
          {rowAsMaps ? (
            <MapGrid
              tensor={rowAsMaps}
              limit={16}
              size={mapSize(Math.min(16, rowAsMaps.shape[0]!), 320, 90)}
            />
          ) : (
            <VectorView values={result.row} />
          )}
          <ScaleKey scale={absMax(result.row)} label={result.distance ? 'Pattern' : 'Weights'} />
        </figure>
      </div>
      <SumTable
        result={result}
        recorded={softmax ? null : outputRow[unit]!}
        distance={result.distance}
      />
      {softmax ? <SoftmaxTable probabilities={outputRow} labels={labels} /> : null}
    </>
  );
}

function SoftmaxTable({
  probabilities,
  labels,
}: {
  probabilities: Float32Array;
  labels: readonly string[] | null;
}) {
  const rows = softmaxRows(probabilities, labels, 8);
  return (
    <section className={styles.subsection}>
      <h4>Softmax over all {count(probabilities.length)} outputs</h4>
      <p className={styles.muted}>
        Each score z becomes e^z, then each is divided by the sum of all of them, so the outputs add
        up to 1. Shown relative to the largest score.
      </p>
      <table className={styles.table}>
        <thead>
          <tr>
            <th scope="col">Output</th>
            <th scope="col">z − z(top)</th>
            <th scope="col">e^(z − z(top))</th>
            <th scope="col">Probability</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.index}>
              <td>{row.label}</td>
              <td>{formatValue(row.offset)}</td>
              <td>{formatValue(Math.exp(row.offset))}</td>
              <td>{(row.probability * 100).toFixed(3)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

function NormInside({
  spec,
  step,
  weights,
  target,
  onTarget,
}: {
  spec: NetworkSpec;
  step: PassStep;
  weights: NetworkWeights;
  target: UnitTarget;
  onTarget(target: UnitTarget): void;
}) {
  const maps = step.input!.shape.length === 3;
  const [, height, width] = maps
    ? (step.input!.shape as [number, number, number])
    : [0, 1, step.input!.data.length];
  const index = maps ? target.y * width + target.x : target.x;
  const result = useMemo(
    () => normUnit(spec, step, weights, target.channel, index),
    [spec, step, weights, target.channel, index],
  );
  return (
    <>
      <p className={styles.explain}>
        {result.op === 'local-response'
          ? `Map ${target.channel + 1}, row ${target.y + 1}, column ${target.x + 1}: divided by how strongly the same place responds in the neighbouring maps.`
          : result.op === 'batch'
            ? `Map ${target.channel + 1}: every value is shifted by the map’s mean and divided by its spread, then scaled and shifted by trained values.`
            : 'Every value of a position is shifted by the position’s mean and divided by its spread, then scaled and shifted by trained values.'}
      </p>
      {maps ? (
        <div className={styles.insideRow}>
          <figure className={styles.side}>
            <figcaption>Input map {target.channel + 1} · click to pick a value</figcaption>
            <MapCanvas
              values={step.input!.data.subarray(
                target.channel * height * width,
                (target.channel + 1) * height * width,
              )}
              width={width}
              height={height}
              scale={absMax(step.input!.data)}
              size={220}
              mark={{ x: target.x, y: target.y }}
              onPick={(x, y) => onTarget({ ...target, x, y })}
            />
          </figure>
        </div>
      ) : null}
      <div className={styles.equations}>
        <Equals label="Input value" value={result.input} />
        {result.op === 'local-response' ? (
          <>
            {result.neighbours.map((entry) => (
              <Equals key={entry.map} label={`Map ${entry.map + 1} value`} value={entry.value} />
            ))}
            <Equals
              label="Divided by (2 + 0.0001 × sum of squares)^0.75"
              value={result.output}
              strong
            />
          </>
        ) : (
          <>
            <Equals label="Mean" value={result.mean!} />
            <Equals label="Variance" value={result.variance!} />
            <Equals
              label="(x − mean) / √(variance + 0.00001)"
              value={(result.input - result.mean!) / Math.sqrt(result.variance! + 1e-5)}
            />
            <Equals label="× scale" value={result.scale!} />
            <Equals label="+ shift" value={result.shift!} />
            <Equals label="Output" value={result.output} strong />
          </>
        )}
      </div>
    </>
  );
}

function SequenceInside({
  step,
  target,
  onTarget,
}: {
  step: PassStep;
  target: UnitTarget;
  onTarget(target: UnitTarget): void;
}) {
  const [head, setHead] = useState(0);
  const [which, setWhich] = useState(0);
  const attention = step.attention[Math.min(which, step.attention.length - 1)];
  const position = target.y;
  const width = step.output.shape[1]!;
  const row = step.output.data.subarray(position * width, (position + 1) * width);
  const gates = step.gates;
  const units = gates?.units ?? 0;
  const unit = Math.min(target.channel, Math.max(0, units - 1));
  const gateAt = (gate: number) =>
    gates!.values[(position * gates!.values.length) / step.output.shape[0]! + gate * units + unit]!;
  return (
    <>
      <div className={styles.insideRow}>
        <figure className={styles.side}>
          <figcaption>Output · one row per word · click a row</figcaption>
          <SequenceHeat
            tensor={step.output}
            tokens={step.tokens}
            selected={position}
            onPick={(y) => onTarget({ ...target, y })}
          />
        </figure>
        <figure className={styles.side}>
          <figcaption>
            “{step.tokens?.[position] ?? position + 1}” · its {count(width)} values
          </figcaption>
          <VectorView
            values={row}
            selected={gates ? unit : null}
            onPick={(index) => onTarget({ ...target, channel: index })}
          />
          <ScaleKey scale={absMax(row)} />
        </figure>
      </div>
      {attention ? (
        <section className={styles.subsection}>
          <div className={styles.subHeader}>
            <h4>{attention.label}</h4>
            {step.attention.length > 1 ? (
              <div className={styles.segmented} role="tablist">
                {step.attention.map((entry, index) => (
                  <button
                    key={entry.label}
                    type="button"
                    role="tab"
                    aria-selected={index === which}
                    onClick={() => setWhich(index)}
                  >
                    {entry.label}
                  </button>
                ))}
              </div>
            ) : null}
            <div className={styles.segmented} role="tablist" aria-label="Head">
              {Array.from({ length: attention.heads }, (_, index) => (
                <button
                  key={index}
                  type="button"
                  role="tab"
                  aria-selected={index === head}
                  data-off={step.silenced.includes(index) || undefined}
                  onClick={() => setHead(index)}
                >
                  {index + 1}
                </button>
              ))}
            </div>
          </div>
          <div className={styles.insideRow}>
            <AttentionMatrix
              values={attention.values.subarray(
                head * attention.queries.length * attention.keys.length,
                (head + 1) * attention.queries.length * attention.keys.length,
              )}
              queries={attention.queries}
              keys={attention.keys}
              size={Math.min(360, attention.keys.length * 48)}
              selected={position}
              onPick={(query) => onTarget({ ...target, y: query })}
            />
            <div className={styles.equations}>
              <p className={styles.muted}>
                Head {head + 1}: “{attention.queries[position]}” compares its query with every key
                (dot product ÷ √{width / attention.heads}), turns the scores into shares with a
                softmax, and takes that share of each value.
              </p>
              {attention.keys.map((key, index) => {
                const share =
                  attention.values[
                    (head * attention.queries.length + position) * attention.keys.length + index
                  ]!;
                return <Equals key={index} label={`Share of “${key}”`} value={share} />;
              })}
              {step.silenced.includes(head) ? (
                <p className={styles.check}>
                  This head is switched off: its output is set to zero.
                </p>
              ) : null}
            </div>
          </div>
        </section>
      ) : null}
      {gates && gates.cell === 'lstm' ? (
        <section className={styles.subsection}>
          <h4>
            Cell {unit + 1} reading “{step.tokens?.[position] ?? position + 1}”
          </h4>
          <p className={styles.muted}>
            Four gates read the word and the previous state. The cell keeps f of its old memory,
            adds i × g, and lets o of it out.
          </p>
          <div className={styles.equations}>
            <Equals label="Input gate i" value={gateAt(0)} />
            <Equals label="Forget gate f" value={gateAt(1)} />
            <Equals label="Candidate g" value={gateAt(2)} />
            <Equals label="Output gate o" value={gateAt(3)} />
            <Equals
              label="Memory c = f × c(before) + i × g"
              value={gates.cells ? gates.cells[position * units + unit]! : 0}
            />
            <Equals
              label="Output h = o × tanh(c)"
              value={step.output.data[position * width + unit]!}
              strong
            />
          </div>
          <div className={styles.insideRow}>
            {['Input gate', 'Forget gate', 'Candidate', 'Output gate'].map((label, gate) => (
              <figure key={label} className={styles.side}>
                <figcaption>{label} for every cell</figcaption>
                <VectorView
                  values={gates.values.subarray(
                    position * 4 * units + gate * units,
                    position * 4 * units + (gate + 1) * units,
                  )}
                  scale={1}
                />
              </figure>
            ))}
          </div>
        </section>
      ) : null}
      {gates && gates.cell === 'gru' ? (
        <section className={styles.subsection}>
          <h4>Unit {unit + 1}</h4>
          <div className={styles.equations}>
            <Equals label="Reset gate r" value={gateAt(0)} />
            <Equals label="Update gate z" value={gateAt(1)} />
            <Equals label="Candidate n" value={gateAt(2)} />
            <Equals
              label="h = (1 − z) × n + z × h(before)"
              value={step.output.data[position * width + unit]!}
              strong
            />
          </div>
        </section>
      ) : null}
    </>
  );
}

function ResidualInside({ step }: { step: PassStep }) {
  return (
    <>
      <p className={styles.explain}>
        Inside the block, from left to right. The first{' '}
        {Math.min(16, step.inner[0]?.tensor.shape[0] ?? 16)} maps of each stage are shown. The
        output is ReLU(expanded maps + shortcut).
      </p>
      <div className={styles.blockStages}>
        {step.inner.map((stage) => (
          <figure key={stage.label} className={styles.side}>
            <figcaption>
              {stage.label} · {formatShape(stage.tensor.shape)}
            </figcaption>
            <MapGrid tensor={stage.tensor} limit={16} size={mapSize(16, 220, 60)} />
          </figure>
        ))}
        <figure className={styles.side}>
          <figcaption>Output · {formatShape(step.output.shape)}</figcaption>
          <MapGrid tensor={step.output} limit={16} size={mapSize(16, 220, 60)} />
        </figure>
      </div>
    </>
  );
}

interface Props {
  spec: NetworkSpec;
  step: PassStep;
  entry: LayerAnalysis;
  weights: NetworkWeights;
  target: UnitTarget | null;
  labels: readonly string[] | null;
  about: string;
  onTarget(target: UnitTarget): void;
  onBack(): void;
}

/** A step taken apart: the arithmetic for one unit, with the values it reads. */
export function StepInside({
  spec,
  step,
  entry,
  weights,
  target,
  labels,
  about,
  onTarget,
  onBack,
}: Props) {
  const layer = entry.layer;
  const unit = target ?? {
    channel: 0,
    y: Math.floor((step.output.shape[1] ?? 1) / 2),
    x: Math.floor((step.output.shape[2] ?? 1) / 2),
  };
  const sequenceUnit = target ?? { channel: 0, y: 0, x: 0 };
  let body: ReactNode;
  switch (layer.kind) {
    case 'conv':
      body = step.skipped ? null : (
        <ConvInside spec={spec} step={step} weights={weights} target={unit} onTarget={onTarget} />
      );
      break;
    case 'pool':
      body = step.skipped ? null : (
        <PoolInside spec={spec} step={step} weights={weights} target={unit} onTarget={onTarget} />
      );
      break;
    case 'norm':
      body = step.skipped ? null : (
        <NormInside
          spec={spec}
          step={step}
          weights={weights}
          target={step.sequence ? sequenceUnit : unit}
          onTarget={onTarget}
        />
      );
      break;
    case 'dense':
      body = step.skipped ? null : (
        <DenseInside
          spec={spec}
          step={step}
          weights={weights}
          target={target ?? { channel: 0, y: 0, x: 0 }}
          labels={labels}
          onTarget={onTarget}
        />
      );
      break;
    case 'embedding':
    case 'recurrent':
    case 'transformer':
      body = <SequenceInside step={step} target={sequenceUnit} onTarget={onTarget} />;
      break;
    case 'residual':
      body = step.skipped ? null : <ResidualInside step={step} />;
      break;
    case 'global-pool':
      body = (
        <p className={styles.explain}>
          Map {unit.channel + 1} averages to {formatValue(step.output.data[unit.channel] ?? 0)}.
        </p>
      );
      break;
    case 'input':
      body = (
        <>
          <p className={styles.explain}>{about}</p>
          {isImage(step.output) ? (
            <ImageCanvas tensor={step.output} size={320} />
          ) : step.output.shape.length === 3 ? (
            <MapGrid tensor={step.output} limit={3} size={320} />
          ) : (
            <VectorView values={step.output.data} />
          )}
          <ScaleKey scale={absMax(step.output.data)} label="Values" />
        </>
      );
      break;
  }
  const name = moduleNames(spec)[step.layer]!;
  return (
    <article className={styles.step}>
      <header className={styles.stepHeader}>
        <div>
          <p className={styles.eyebrow}>
            Inside {step.title} · {layerKind(entry)} · code name {name}
          </p>
          <h3>How the numbers are made</h3>
        </div>
        <button type="button" className={styles.toggle} onClick={onBack}>
          <ArrowLeft size={13} strokeWidth={1.8} />
          Back to the step
        </button>
      </header>
      {step.skipped ? (
        <p className={styles.explain}>This step is skipped: its output is its input, unchanged.</p>
      ) : null}
      {body}
    </article>
  );
}
