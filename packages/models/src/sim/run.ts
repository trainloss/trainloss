import {
  analyzeNetwork,
  inputMaps,
  type NetworkAnalysis,
  type NetworkLayer,
  type NetworkSpec,
} from '../network';
import {
  activate,
  attention,
  batchNorm,
  convolve,
  layerNorm,
  linear,
  localResponse,
  pool,
  rbf,
  recurrent,
  sinusoids,
  sizeOf,
  tensor,
  type Tensor,
} from './ops';
import { moduleNames, usesMapConv } from './parameters';
import type { NetworkWeights } from './weights';

/** Changes to a pass that keep the weights: steps skipped and units switched off. */
export interface Ablations {
  /** Step IDs replaced by the identity. */
  skipped: string[];
  /** Maps, units or attention heads set to zero, by step ID. */
  silenced: Record<string, number[]>;
}

export const NO_ABLATIONS: Ablations = { skipped: [], silenced: {} };

/** What a pass reads: a tensor, or one token sequence for each embedding in order. */
export type PassInput =
  | { kind: 'tensor'; tensor: Tensor }
  | { kind: 'tokens'; sequences: { ids: number[]; labels: string[] }[] };

/** One step of a pass as planned before it runs. */
export interface PlannedStep {
  /** The layer name, or `name#n` for block or stacked layer n (from 1). */
  id: string;
  layer: number;
  part: number | null;
  /** Blocks or stacked layers in the layer, for steps that are one of several. */
  parts: number | null;
  title: string;
}

export interface StepAttention {
  label: string;
  heads: number;
  queries: string[];
  keys: string[];
  /** [heads, queries, keys] */
  values: Float32Array;
}

export interface StepGates {
  cell: 'lstm' | 'gru' | 'simple';
  units: number;
  /** [positions, gates × units] after each gate's nonlinearity. */
  values: Float32Array;
  /** LSTM cell states, [positions, units]. */
  cells: Float32Array | null;
  /** The state the layer started from, when it came from another layer. */
  startedFrom: string | null;
}

export interface PassStep extends PlannedStep {
  input: Tensor | null;
  output: Tensor;
  /** Output rows are positions of a sequence. */
  sequence: boolean;
  /** Labels of the positions, for sequence steps. */
  tokens: string[] | null;
  skipped: boolean;
  silenced: number[];
  attention: StepAttention[];
  gates: StepGates | null;
  /** The first maps of each stage inside a residual block. */
  inner: { label: string; tensor: Tensor }[];
  /**
   * Inside a transformer layer, every vector each sublayer reads and writes, by name:
   * selfInput, selfOutput, afterSelf, crossInput, crossOutput, afterCross, memory,
   * ffInput, ffHidden, ffOutput, afterFf and, after the last layer of a pre-norm stack,
   * finalNorm. Each is [positions, width], except ffHidden ([positions, ffn]) and memory
   * ([source positions, width]).
   */
  stages: Record<string, Tensor>;
}

const INNER_MAPS = 16;

function stepsOf(layer: NetworkLayer): number | null {
  if (layer.kind === 'residual') return layer.blocks;
  if (layer.kind === 'recurrent' || layer.kind === 'transformer') return layer.layers;
  return null;
}

/** The steps a pass goes through, one per layer and one per block or stacked layer. */
export function planPass(spec: NetworkSpec): PlannedStep[] {
  const steps: PlannedStep[] = [];
  spec.layers.forEach((layer, index) => {
    const parts = stepsOf(layer);
    if (parts === null) {
      steps.push({ id: layer.name, layer: index, part: null, parts: null, title: layer.name });
      return;
    }
    const noun = layer.kind === 'residual' ? 'block' : 'layer';
    for (let part = 0; part < parts; part += 1) {
      steps.push({
        id: `${layer.name}#${part + 1}`,
        layer: index,
        part,
        parts,
        title: parts > 1 ? `${layer.name}, ${noun} ${part + 1} of ${parts}` : layer.name,
      });
    }
  });
  return steps;
}

function copy(source: Tensor): Tensor {
  return { shape: source.shape.slice(), data: source.data.slice() };
}

function sameShape(a: readonly number[], b: readonly number[]): boolean {
  return a.length === b.length && a.every((size, index) => size === b[index]);
}

/** Sets maps, units or sequence columns to zero. */
function silence(values: Tensor, units: readonly number[], sequence: boolean): void {
  if (!units.length) return;
  if (sequence) {
    const width = values.shape[1]!;
    for (let start = 0; start < values.data.length; start += width) {
      for (const unit of units) if (unit < width) values.data[start + unit] = 0;
    }
    return;
  }
  const plane = sizeOf(values.shape.slice(1));
  for (const unit of units) {
    if (unit < values.shape[0]!) values.data.fill(0, unit * plane, (unit + 1) * plane);
  }
}

function firstMaps(values: Tensor): Tensor {
  const [channels, ...rest] = values.shape as [number, ...number[]];
  const keep = Math.min(channels, INNER_MAPS);
  const plane = sizeOf(rest);
  return { shape: [keep, ...rest], data: values.data.slice(0, keep * plane) };
}

export interface PassOptions {
  ablations?: Ablations;
  /** Called as each step finishes, for showing steps while later ones run. */
  onStep?(step: PassStep, index: number, total: number): void;
}

/**
 * Runs one example through a network and records every step. The arithmetic follows the
 * PyTorch modules TrainLoss generates for the same network, so a notebook given the same
 * weights reproduces these numbers.
 */
export function runNetwork(
  spec: NetworkSpec,
  weights: NetworkWeights,
  input: PassInput,
  options: PassOptions = {},
  analysis: NetworkAnalysis = analyzeNetwork(spec),
): PassStep[] {
  const ablations = options.ablations ?? NO_ABLATIONS;
  const skipped = new Set(ablations.skipped);
  const names = moduleNames(spec);
  const byName = new Map(spec.layers.map((layer, index) => [layer.name, index]));
  const plan = planPass(spec);
  const steps: PassStep[] = [];
  const finals = new Map<string, { hidden: Float32Array; cell: Float32Array | null }[]>();
  const stackOutputs = new Map<string, Tensor>();
  const memoryTokens = new Map<string, string[]>();
  let sequences = 0;
  // Held in an object because `record` replaces it.
  const flow: { current: Tensor | null } = { current: null };
  let tokens: string[] | null = null;

  const vector = (key: string) => weights.values(key);
  const record = (
    planned: PlannedStep,
    stepInput: Tensor | null,
    output: Tensor,
    sequence: boolean,
    extra: Partial<Pick<PassStep, 'attention' | 'gates' | 'inner' | 'stages'>> = {},
  ) => {
    const units = ablations.silenced[planned.id] ?? [];
    const layer = spec.layers[planned.layer]!;
    // Heads are silenced inside the attention, and output classes before their
    // softmax or distance; other units after the step.
    const scored =
      layer.kind === 'dense' && (layer.activation === 'softmax' || layer.activation === 'rbf');
    if (layer.kind !== 'transformer' && !scored) silence(output, units, sequence);
    const step: PassStep = {
      ...planned,
      input: stepInput,
      output,
      sequence,
      tokens: sequence ? tokens : null,
      skipped: skipped.has(planned.id),
      silenced: units,
      attention: extra.attention ?? [],
      gates: extra.gates ?? null,
      inner: extra.inner ?? [],
      stages: extra.stages ?? {},
    };
    steps.push(step);
    options.onStep?.(step, steps.length - 1, plan.length);
    flow.current = output;
  };

  for (const planned of plan) {
    const layer = spec.layers[planned.layer]!;
    const entry = analysis.layers[planned.layer]!;
    const name = names[planned.layer]!;
    const previous = flow.current;

    if (skipped.has(planned.id)) {
      if (!previous || layer.kind === 'input' || layer.kind === 'embedding') {
        throw new Error(`${planned.title} cannot be skipped: it starts the data`);
      }
      const expected =
        layer.kind === 'recurrent' || layer.kind === 'transformer'
          ? [previous.shape[0]!, entry.output[0]!]
          : entry.output;
      if (!sameShape(previous.shape, expected)) {
        throw new Error(
          `${planned.title} cannot be skipped: its output shape differs from its input`,
        );
      }
      if (layer.kind === 'transformer' && planned.part === layer.layers - 1) {
        stackOutputs.set(layer.name, previous);
        memoryTokens.set(layer.name, tokens ?? []);
      }
      record(planned, previous, copy(previous), previous.shape.length === 2 && tokens !== null);
      continue;
    }

    switch (layer.kind) {
      case 'input': {
        if (input.kind !== 'tensor') throw new Error('This network reads a tensor, not tokens');
        if (!sameShape(input.tensor.shape, layer.shape)) {
          throw new Error(
            `The input is ${input.tensor.shape.join(' × ')}, but ${layer.name} expects ${layer.shape.join(' × ')}`,
          );
        }
        record(planned, null, copy(input.tensor), false);
        break;
      }

      case 'conv': {
        const source = previous!;
        const maps = inputMaps(layer, source.shape[0]!);
        const [, outHeight, outWidth] = entry.output as [number, number, number];
        const area = layer.kernel * layer.kernel;
        const mapConv = usesMapConv(layer);
        const all = mapConv ? null : vector(`${name}.weight`);
        const filterSize = maps[0]!.length * area;
        const bias = layer.bias ?? 'map';
        let biasValues: { kind: 'map' | 'unit'; values: Float32Array } | null = null;
        if (bias === 'unit') biasValues = { kind: 'unit', values: vector(`${name}.bias`) };
        else if (bias === 'map') {
          biasValues = {
            kind: 'map',
            values: mapConv
              ? Float32Array.from(maps, (_, filter) => vector(`${name}.filters.${filter}.bias`)[0]!)
              : vector(`${name}.bias`),
          };
        }
        const output = convolve({
          input: source,
          maps,
          kernel: layer.kernel,
          stride: layer.stride ?? 1,
          padding: layer.padding ?? 0,
          outHeight,
          outWidth,
          weights: (filter) =>
            all
              ? all.subarray(filter * filterSize, (filter + 1) * filterSize)
              : vector(`${name}.filters.${filter}.weight`),
          bias: biasValues,
        });
        activate(output, layer.activation);
        record(planned, source, output, false);
        break;
      }

      case 'pool': {
        const source = previous!;
        const [, outHeight, outWidth] = entry.output as [number, number, number];
        const op = layer.op === 'subsample' ? 'sum' : layer.op;
        const output = pool(
          source,
          op,
          layer.size,
          layer.stride ?? layer.size,
          layer.padding ?? 0,
          outHeight,
          outWidth,
        );
        if (layer.op === 'subsample') {
          const coef = vector(`${name}.coef`);
          const shift = vector(`${name}.bias`);
          const plane = outHeight * outWidth;
          for (let channel = 0; channel < output.shape[0]!; channel += 1) {
            for (let i = 0; i < plane; i += 1) {
              const at = channel * plane + i;
              output.data[at] = output.data[at]! * coef[channel]! + shift[channel]!;
            }
          }
        }
        activate(output, layer.activation);
        record(planned, source, output, false);
        break;
      }

      case 'global-pool': {
        const source = previous!;
        const channels = source.shape[0]!;
        const plane = sizeOf(source.shape.slice(1));
        const output = tensor([channels]);
        for (let channel = 0; channel < channels; channel += 1) {
          let sum = 0;
          for (let i = 0; i < plane; i += 1) sum += source.data[channel * plane + i]!;
          output.data[channel] = sum / plane;
        }
        record(planned, source, output, false);
        break;
      }

      case 'norm': {
        const source = previous!;
        const sequence = entry.sequence;
        let output: Tensor;
        if (layer.op === 'local-response') output = localResponse(source);
        else if (layer.op === 'batch') {
          output = batchNorm(source, vector(`${name}.weight`), vector(`${name}.bias`));
        } else output = layerNorm(source, vector(`${name}.weight`), vector(`${name}.bias`));
        activate(output, layer.activation);
        record(planned, source, output, sequence && tokens !== null);
        break;
      }

      case 'dense': {
        const source = previous!;
        const sequence = entry.sequence || (source.shape.length === 2 && tokens !== null);
        const positions = sequence ? source.shape[0]! : 1;
        const inputs = sequence ? source.shape[1]! : source.data.length;
        const key = layer.shares
          ? `${names[byName.get(layer.shares)!]}.weight`
          : layer.activation === 'rbf'
            ? `${name}.centers`
            : `${name}.weight`;
        const row = (unit: number, out: Float32Array) => weights.row(key, unit, out);
        let data: Float32Array;
        if (layer.activation === 'rbf') data = rbf(source.data, layer.units, row);
        else {
          const bias = (layer.bias ?? true) ? vector(`${name}.bias`) : null;
          data = linear(source.data, positions, inputs, layer.units, row, bias);
        }
        // A silenced class can never win: no probability, or no distance can reach it.
        const silenced = ablations.silenced[planned.id] ?? [];
        if (silenced.length && (layer.activation === 'softmax' || layer.activation === 'rbf')) {
          const fill = layer.activation === 'softmax' ? -Infinity : Infinity;
          for (let start = 0; start < data.length; start += layer.units) {
            for (const unit of silenced) if (unit < layer.units) data[start + unit] = fill;
          }
        }
        const output = tensor(sequence ? [positions, layer.units] : [layer.units], data);
        activate(output, layer.activation);
        record(planned, source, output, sequence);
        break;
      }

      case 'embedding': {
        if (input.kind !== 'tokens') throw new Error('This network reads tokens');
        const sequence = input.sequences[Math.min(sequences, input.sequences.length - 1)];
        sequences += 1;
        if (!sequence?.ids.length) throw new Error('The input has no tokens');
        tokens = sequence.labels;
        const table = layer.shares
          ? `${names[byName.get(layer.shares)!]}.weight`
          : `${name}.weight`;
        const width = layer.width;
        const output = tensor([sequence.ids.length, width]);
        const scratch = new Float32Array(width);
        sequence.ids.forEach((id, position) => {
          if (id < 0 || id >= layer.vocab) throw new Error(`Token ${id} is outside the vocabulary`);
          output.data.set(weights.row(table, id, scratch), position * width);
        });
        if (layer.positions?.kind === 'sinusoidal') {
          // The Transformer scales embeddings by √width before adding positions.
          const scale = Math.sqrt(width);
          const positions = sinusoids(sequence.ids.length, width);
          for (let i = 0; i < output.data.length; i += 1) {
            output.data[i] = output.data[i]! * scale + positions[i]!;
          }
        } else if (layer.positions?.kind === 'learned') {
          const positionsKey = `${name}_positions.weight`;
          for (let position = 0; position < sequence.ids.length; position += 1) {
            const row = weights.row(positionsKey, position, scratch);
            for (let i = 0; i < width; i += 1) output.data[position * width + i]! += row[i]!;
          }
        }
        record(planned, null, output, true);
        break;
      }

      case 'recurrent': {
        const source = previous!;
        const stacked = planned.part!;
        const positions = source.shape[0]!;
        const inputs = source.shape[1]!;
        const startStates = layer.state ? finals.get(layer.state) : undefined;
        const start = startStates?.[stacked] ?? null;
        const result = recurrent(
          layer.cell,
          source.data,
          positions,
          inputs,
          layer.units,
          {
            inputWeights: vector(`${name}.weight_ih_l${stacked}`),
            recurrentWeights: vector(`${name}.weight_hh_l${stacked}`),
            inputBias: vector(`${name}.bias_ih_l${stacked}`),
            recurrentBias: vector(`${name}.bias_hh_l${stacked}`),
          },
          start,
        );
        const states = finals.get(layer.name) ?? [];
        states[stacked] = { hidden: result.finalHidden, cell: result.finalCell };
        finals.set(layer.name, states);
        record(planned, source, tensor([positions, layer.units], result.outputs), true, {
          gates: {
            cell: layer.cell,
            units: layer.units,
            values: result.gates,
            cells: result.cells,
            startedFrom: start ? layer.state! : null,
          },
        });
        break;
      }

      case 'residual': {
        const source = previous!;
        const block = planned.part!;
        const prefix = `${name}.${block}`;
        const stride = block === 0 ? layer.stride : 1;
        const out = layer.width * layer.expansion;
        const conv = (
          values: Tensor,
          key: string,
          kernel: number,
          step: number,
          padding: number,
        ) => {
          const shape = weights.tensor(`${prefix}.${key}.weight`).shape;
          const [filters, channels] = shape as [number, number];
          const [, height, width] = values.shape as [number, number, number];
          const outHeight = Math.floor((height + 2 * padding - kernel) / step) + 1;
          const outWidth = Math.floor((width + 2 * padding - kernel) / step) + 1;
          const all = vector(`${prefix}.${key}.weight`);
          const size = channels * kernel * kernel;
          const read = Array.from({ length: channels }, (_, index) => index);
          return convolve({
            input: values,
            maps: Array.from({ length: filters }, () => read),
            kernel,
            stride: step,
            padding,
            outHeight,
            outWidth,
            weights: (filter) => all.subarray(filter * size, (filter + 1) * size),
            bias: null,
          });
        };
        const norm = (values: Tensor, key: string) =>
          batchNorm(values, vector(`${prefix}.${key}.weight`), vector(`${prefix}.${key}.bias`));
        // The stride sits on the first 1 × 1 convolution, as in the paper.
        const reduced = norm(conv(source, 'conv1', 1, stride, 0), 'bn1');
        activate(reduced, 'relu');
        const middle = norm(conv(reduced, 'conv2', 3, 1, 1), 'bn2');
        activate(middle, 'relu');
        const expanded = norm(conv(middle, 'conv3', 1, 1, 0), 'bn3');
        const projection = weights.has(`${prefix}.downsample.0.weight`);
        const shortcut = projection
          ? norm(conv(source, 'downsample.0', 1, stride, 0), 'downsample.1')
          : source;
        if (!projection && source.shape[0] !== out) {
          throw new Error(`${planned.title} has no projection for its shortcut`);
        }
        const output = tensor(expanded.shape.slice());
        for (let i = 0; i < output.data.length; i += 1) {
          output.data[i] = expanded.data[i]! + shortcut.data[i]!;
        }
        activate(output, 'relu');
        record(planned, source, output, false, {
          inner: [
            { label: '1 × 1 reduce', tensor: firstMaps(reduced) },
            { label: '3 × 3', tensor: firstMaps(middle) },
            { label: '1 × 1 expand', tensor: firstMaps(expanded) },
            { label: projection ? 'Projected shortcut' : 'Shortcut', tensor: firstMaps(shortcut) },
          ],
        });
        break;
      }

      case 'transformer': {
        const source = previous!;
        const stacked = planned.part!;
        const prefix = `${name}.layers.${stacked}`;
        const positions = source.shape[0]!;
        const width = source.shape[1]!;
        const heads = new Set(ablations.silenced[planned.id] ?? []);
        const labels = tokens ?? [];
        const memory = layer.attends ? stackOutputs.get(layer.attends) : undefined;
        if (layer.attends && !memory)
          throw new Error(`${layer.name} has no ${layer.attends} output to read`);
        const memoryLabels = layer.attends ? (memoryTokens.get(layer.attends) ?? []) : labels;
        const attentionWeights = (key: string) => ({
          inProj: vector(`${prefix}.${key}.in_proj_weight`),
          inBias: vector(`${prefix}.${key}.in_proj_bias`),
          outProj: vector(`${prefix}.${key}.out_proj.weight`),
          outBias: vector(`${prefix}.${key}.out_proj.bias`),
        });
        const norm = (values: Float32Array, index: number) =>
          layerNorm(
            tensor([positions, width], values),
            vector(`${prefix}.norm${index}.weight`),
            vector(`${prefix}.norm${index}.bias`),
          ).data;
        const add = (a: Float32Array, b: Float32Array) => a.map((value, i) => value + b[i]!);
        const stages: Record<string, Tensor> = {};
        const keep = (key: string, values: Float32Array, rows = positions) => {
          stages[key] = tensor([rows, values.length / rows], values.slice());
          return values;
        };
        const feedForward = (values: Float32Array) => {
          keep('ffInput', values);
          const hidden = linear(
            values,
            positions,
            width,
            layer.ffn,
            (unit, out) => weights.row(`${prefix}.linear1.weight`, unit, out),
            vector(`${prefix}.linear1.bias`),
          );
          activate(tensor([positions, layer.ffn], hidden), 'relu');
          keep('ffHidden', hidden);
          return keep(
            'ffOutput',
            linear(
              hidden,
              positions,
              layer.ffn,
              width,
              (unit, out) => weights.row(`${prefix}.linear2.weight`, unit, out),
              vector(`${prefix}.linear2.bias`),
            ),
          );
        };
        const recorded: StepAttention[] = [];
        const selfAttend = (values: Float32Array) => {
          keep('selfInput', values);
          const result = attention(
            values,
            positions,
            values,
            positions,
            width,
            layer.heads,
            attentionWeights('self_attn'),
            layer.role === 'decoder',
            heads,
          );
          recorded.push({
            label: layer.role === 'decoder' ? 'Masked self-attention' : 'Self-attention',
            heads: layer.heads,
            queries: labels,
            keys: labels,
            values: result.weights,
          });
          return keep('selfOutput', result.output);
        };
        const crossAttend = (values: Float32Array) => {
          keep('crossInput', values);
          keep('memory', memory!.data, memory!.shape[0]!);
          const result = attention(
            values,
            positions,
            memory!.data,
            memory!.shape[0]!,
            width,
            layer.heads,
            attentionWeights('multihead_attn'),
            false,
          );
          recorded.push({
            label: 'Cross-attention',
            heads: layer.heads,
            queries: labels,
            keys: memoryLabels,
            values: result.weights,
          });
          return keep('crossOutput', result.output);
        };
        let x = source.data;
        const normIndex = { self: 1, cross: 2, ff: layer.attends ? 3 : 2 };
        if (layer.norm === 'post') {
          x = keep('afterSelf', norm(add(x, selfAttend(x)), normIndex.self));
          if (layer.attends) x = keep('afterCross', norm(add(x, crossAttend(x)), normIndex.cross));
          x = keep('afterFf', norm(add(x, feedForward(x)), normIndex.ff));
        } else {
          x = keep('afterSelf', add(x, selfAttend(norm(x, normIndex.self))));
          if (layer.attends) x = keep('afterCross', add(x, crossAttend(norm(x, normIndex.cross))));
          x = keep('afterFf', add(x, feedForward(norm(x, normIndex.ff))));
          if (stacked === layer.layers - 1) {
            x = keep(
              'finalNorm',
              layerNorm(
                tensor([positions, width], x),
                vector(`${name}.norm.weight`),
                vector(`${name}.norm.bias`),
              ).data,
            );
          }
        }
        const output = tensor([positions, width], x);
        if (stacked === layer.layers - 1) {
          stackOutputs.set(layer.name, output);
          memoryTokens.set(layer.name, labels);
        }
        record(planned, source, output, true, { attention: recorded, stages });
        break;
      }
    }
  }
  return steps;
}
