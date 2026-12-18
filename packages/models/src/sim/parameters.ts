import {
  analyzeNetwork,
  inputMaps,
  type Activation,
  type ConvLayer,
  type NetworkAnalysis,
  type NetworkLayer,
  type NetworkSpec,
} from '../network';

/**
 * Every tensor of a network under the name PyTorch gives it in the code TrainLoss
 * generates, so weights trained from that code load here and the forward pass in the app
 * and in a notebook read the same numbers.
 */

/** How an untrained tensor is filled. */
export type Init =
  /** Uniform values with this standard deviation. */
  | { kind: 'random'; std: number }
  | { kind: 'constant'; value: number }
  /** +1 or -1 at random (LeNet-5's output codes). */
  | { kind: 'signs' }
  /** Sparse random +1 and -1 wiring that is never trained (the Mark I's plugboard). */
  | { kind: 'wiring'; density: number }
  /** Edge, bar and color filters laid out by hand, for a first convolution. */
  | { kind: 'edges' };

export interface ParameterTensor {
  /** The PyTorch state-dict key. */
  key: string;
  shape: number[];
  /** Index of the layer in the spec. */
  layer: number;
  /** Block, stacked layer or filter the tensor belongs to, if any. */
  part: number | null;
  /** What the tensor is for, in words. */
  role: string;
  /** False for fixed wiring, which PyTorch keeps as a buffer. */
  trainable: boolean;
  init: Init;
}

const ZERO: Init = { kind: 'constant', value: 0 };
const ONE: Init = { kind: 'constant', value: 1 };

const PYTHON_KEYWORDS = new Set([
  'and',
  'as',
  'assert',
  'async',
  'await',
  'break',
  'class',
  'continue',
  'def',
  'del',
  'elif',
  'else',
  'except',
  'false',
  'finally',
  'for',
  'from',
  'global',
  'if',
  'import',
  'in',
  'is',
  'lambda',
  'none',
  'nonlocal',
  'not',
  'or',
  'pass',
  'raise',
  'return',
  'true',
  'try',
  'while',
  'with',
  'yield',
  'input',
  'type',
  'self',
]);

/** A layer name as a Python attribute: "Association units" becomes association_units. */
export function pythonName(name: string): string {
  let result = name
    .normalize('NFKD')
    .replace(/[^\w]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .toLowerCase();
  if (!result) result = 'layer';
  if (/^\d/.test(result)) result = `layer_${result}`;
  if (PYTHON_KEYWORDS.has(result)) result = `${result}_layer`;
  return result;
}

/** Python attribute names for every layer, made unique. */
export function moduleNames(spec: NetworkSpec): string[] {
  const used = new Map<string, number>();
  return spec.layers.map((layer) => {
    const base = pythonName(layer.name);
    const count = used.get(base) ?? 0;
    used.set(base, count + 1);
    return count ? `${base}_${count + 1}` : base;
  });
}

/** Standard deviation of untrained weights feeding a unit with this many inputs. */
export function initStd(fanIn: number, activation: Activation | undefined): number {
  return activation === 'relu' ? Math.sqrt(2 / fanIn) : Math.sqrt(1 / fanIn);
}

/** True when a convolution needs TrainLoss's MapConv2d instead of nn.Conv2d. */
export function usesMapConv(layer: ConvLayer): boolean {
  return Boolean(layer.table) || layer.inputsPerFilter !== undefined || layer.bias === 'unit';
}

/** The activation that follows a layer, looking past a batch norm that carries it. */
function activationAfter(spec: NetworkSpec, index: number): Activation | undefined {
  const layer = spec.layers[index]!;
  if ('activation' in layer && layer.activation) return layer.activation;
  const next = spec.layers[index + 1];
  if (next?.kind === 'norm' && next.op === 'batch') return next.activation;
  return undefined;
}

function firstConvolution(spec: NetworkSpec): number {
  return spec.layers.findIndex((layer) => layer.kind === 'conv');
}

/** The tensors of every layer, in the order PyTorch lists them. */
export function networkParameters(
  spec: NetworkSpec,
  analysis: NetworkAnalysis = analyzeNetwork(spec),
): ParameterTensor[] {
  const names = moduleNames(spec);
  const tensors: ParameterTensor[] = [];
  const firstConv = firstConvolution(spec);

  spec.layers.forEach((layer: NetworkLayer, index) => {
    const name = names[index]!;
    const entry = analysis.layers[index]!;
    const input = entry.input;
    const add = (
      key: string,
      shape: number[],
      role: string,
      init: Init,
      part: number | null = null,
      trainable = true,
    ) => tensors.push({ key, shape, layer: index, part, role, trainable, init });

    switch (layer.kind) {
      case 'input':
      case 'global-pool':
        return;

      case 'conv': {
        const channels = input![0]!;
        const maps = inputMaps(layer, channels);
        const area = layer.kernel * layer.kernel;
        const activation = activationAfter(spec, index);
        const weightInit = (fanIn: number): Init =>
          index === firstConv && layer.kernel >= 3
            ? { kind: 'edges' }
            : { kind: 'random', std: initStd(fanIn, activation) };
        const bias = layer.bias ?? 'map';
        if (usesMapConv(layer)) {
          maps.forEach((read, filter) => {
            add(
              `${name}.filters.${filter}.weight`,
              [1, read.length, layer.kernel, layer.kernel],
              `Filter ${filter + 1} kernel`,
              weightInit(read.length * area),
              filter,
            );
            if (bias === 'map') {
              add(`${name}.filters.${filter}.bias`, [1], `Filter ${filter + 1} bias`, ZERO, filter);
            }
          });
          if (bias === 'unit') add(`${name}.bias`, entry.output, 'Unit biases', ZERO);
        } else {
          const perFilter = maps[0]!.length;
          add(
            `${name}.weight`,
            [layer.filters, perFilter, layer.kernel, layer.kernel],
            'Kernels',
            weightInit(perFilter * area),
          );
          if (bias === 'map') add(`${name}.bias`, [layer.filters], 'Biases', ZERO);
        }
        return;
      }

      case 'pool':
        if (layer.op === 'subsample') {
          const channels = input![0]!;
          add(`${name}.coef`, [channels], 'Coefficients', {
            kind: 'constant',
            value: 1 / (layer.size * layer.size),
          });
          add(`${name}.bias`, [channels], 'Biases', ZERO);
        }
        return;

      case 'norm': {
        if (layer.op === 'local-response') return;
        const features = layer.op === 'batch' ? input![0]! : input![input!.length - 1]!;
        add(`${name}.weight`, [features], 'Scale', ONE);
        add(`${name}.bias`, [features], 'Shift', ZERO);
        return;
      }

      case 'dense': {
        const inputs = input!.reduce((total, size) => total * size, 1);
        if (layer.shares) {
          if (layer.bias ?? true) add(`${name}.bias`, [layer.units], 'Biases', ZERO);
          return;
        }
        if (layer.activation === 'rbf') {
          add(`${name}.centers`, [layer.units, inputs], 'Class patterns', { kind: 'signs' });
          return;
        }
        if (layer.fixed) {
          add(
            `${name}.weight`,
            [layer.units, inputs],
            'Fixed wiring',
            { kind: 'wiring', density: Math.min(1, 40 / layer.units) },
            null,
            false,
          );
        } else {
          add(`${name}.weight`, [layer.units, inputs], 'Weights', {
            kind: 'random',
            std: initStd(inputs, layer.activation),
          });
        }
        if (layer.bias ?? true) add(`${name}.bias`, [layer.units], 'Biases', ZERO);
        return;
      }

      case 'embedding': {
        if (!layer.shares) {
          add(`${name}.weight`, [layer.vocab, layer.width], 'Token vectors', {
            kind: 'random',
            std: 1 / Math.sqrt(layer.width),
          });
        }
        if (layer.positions?.kind === 'learned') {
          add(
            `${name}_positions.weight`,
            [layer.positions.length, layer.width],
            'Position vectors',
            {
              kind: 'random',
              std: 1 / Math.sqrt(layer.width),
            },
          );
        }
        return;
      }

      case 'recurrent': {
        const gates = { lstm: 4, gru: 3, simple: 1 }[layer.cell];
        const std = 1 / Math.sqrt(layer.units);
        let reads = input![0]!;
        for (let stacked = 0; stacked < layer.layers; stacked += 1) {
          const random: Init = { kind: 'random', std: std / Math.sqrt(3) };
          add(
            `${name}.weight_ih_l${stacked}`,
            [gates * layer.units, reads],
            'Input weights',
            random,
            stacked,
          );
          add(
            `${name}.weight_hh_l${stacked}`,
            [gates * layer.units, layer.units],
            'Recurrent weights',
            random,
            stacked,
          );
          add(`${name}.bias_ih_l${stacked}`, [gates * layer.units], 'Input biases', ZERO, stacked);
          add(
            `${name}.bias_hh_l${stacked}`,
            [gates * layer.units],
            'Recurrent biases',
            ZERO,
            stacked,
          );
          reads = layer.units;
        }
        return;
      }

      case 'residual': {
        let reads = input![0]!;
        const out = layer.width * layer.expansion;
        for (let block = 0; block < layer.blocks; block += 1) {
          const prefix = `${name}.${block}`;
          const conv = (key: string, shape: number[], role: string) =>
            add(
              `${prefix}.${key}.weight`,
              shape,
              role,
              {
                kind: 'random',
                std: Math.sqrt(2 / (shape[1]! * shape[2]! * shape[3]!)),
              },
              block,
            );
          const norm = (key: string, features: number) => {
            add(`${prefix}.${key}.weight`, [features], 'Batch norm scale', ONE, block);
            add(`${prefix}.${key}.bias`, [features], 'Batch norm shift', ZERO, block);
          };
          conv('conv1', [layer.width, reads, 1, 1], '1 × 1 reduce');
          norm('bn1', layer.width);
          conv('conv2', [layer.width, layer.width, 3, 3], '3 × 3');
          norm('bn2', layer.width);
          conv('conv3', [out, layer.width, 1, 1], '1 × 1 expand');
          norm('bn3', out);
          if (block === 0 && (layer.stride !== 1 || reads !== out)) {
            conv('downsample.0', [out, reads, 1, 1], 'Shortcut projection');
            norm('downsample.1', out);
          }
          reads = out;
        }
        return;
      }

      case 'transformer': {
        const width = input![0]!;
        const std = Math.sqrt(1 / width);
        for (let stacked = 0; stacked < layer.layers; stacked += 1) {
          const prefix = `${name}.layers.${stacked}`;
          const attention = (key: string, role: string) => {
            add(
              `${prefix}.${key}.in_proj_weight`,
              [3 * width, width],
              `${role} query, key and value`,
              { kind: 'random', std },
              stacked,
            );
            add(
              `${prefix}.${key}.in_proj_bias`,
              [3 * width],
              `${role} query, key and value biases`,
              ZERO,
              stacked,
            );
            add(
              `${prefix}.${key}.out_proj.weight`,
              [width, width],
              `${role} output`,
              { kind: 'random', std },
              stacked,
            );
            add(`${prefix}.${key}.out_proj.bias`, [width], `${role} output bias`, ZERO, stacked);
          };
          attention('self_attn', 'Self-attention');
          if (layer.attends) attention('multihead_attn', 'Cross-attention');
          add(
            `${prefix}.linear1.weight`,
            [layer.ffn, width],
            'Feed-forward in',
            { kind: 'random', std: Math.sqrt(2 / width) },
            stacked,
          );
          add(`${prefix}.linear1.bias`, [layer.ffn], 'Feed-forward in bias', ZERO, stacked);
          add(
            `${prefix}.linear2.weight`,
            [width, layer.ffn],
            'Feed-forward out',
            { kind: 'random', std: Math.sqrt(1 / layer.ffn) },
            stacked,
          );
          add(`${prefix}.linear2.bias`, [width], 'Feed-forward out bias', ZERO, stacked);
          const norms = layer.attends ? 3 : 2;
          for (let norm = 1; norm <= norms; norm += 1) {
            add(`${prefix}.norm${norm}.weight`, [width], 'Layer norm scale', ONE, stacked);
            add(`${prefix}.norm${norm}.bias`, [width], 'Layer norm shift', ZERO, stacked);
          }
        }
        if (layer.norm === 'pre') {
          add(`${name}.norm.weight`, [width], 'Final layer norm scale', ONE);
          add(`${name}.norm.bias`, [width], 'Final layer norm shift', ZERO);
        }
        return;
      }
    }
  });
  return tensors;
}

/** Trainable values in PyTorch's terms. LSTMs keep two bias vectors where papers count one. */
export function pytorchParameterCount(tensors: readonly ParameterTensor[]): number {
  return tensors
    .filter((tensor) => tensor.trainable)
    .reduce((sum, tensor) => sum + tensor.shape.reduce((total, size) => total * size, 1), 0);
}
