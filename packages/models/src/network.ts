/**
 * Layered networks of any kind, from the perceptron to encoder-decoder transformers.
 * Each layer gives its sizes the way its paper states them, and `analyzeNetwork` works out
 * the shapes between layers and counts the parameters of each one.
 */

export type Activation =
  'threshold' | 'sigmoid' | 'tanh' | 'scaled-tanh' | 'relu' | 'gelu' | 'softmax' | 'rbf' | 'linear';

interface LayerBase {
  /** Short name as the source gives it, such as C1 or conv3_1. */
  name: string;
  /** The section the layer belongs to, such as Encoder or Block 2. */
  group?: string;
  note?: string;
}

/** What one example looks like going in: [channels, height, width] or [values]. */
export interface InputLayer extends LayerBase {
  kind: 'input';
  shape: number[];
  description: string;
}

/** A fully connected layer. Its input is flattened first. */
export interface DenseLayer extends LayerBase {
  kind: 'dense';
  units: number;
  /** Defaults to true. */
  bias?: boolean;
  activation?: Activation;
  /** Connections set by hand or at random and never trained (the Mark I's plugboard). */
  fixed?: boolean;
  /** Name of an embedding whose table this layer reuses as its weight matrix. */
  shares?: string;
}

export interface ConvLayer extends LayerBase {
  kind: 'conv';
  filters: number;
  kernel: number;
  /** Defaults to 1. */
  stride?: number;
  /** Zeros added on each side. Defaults to 0. */
  padding?: number;
  /** Filters split into groups that each read their own share of the input maps. */
  groups?: number;
  /** Input maps each filter reads, when filters read only some of them (LeNet-5's C3). */
  inputsPerFilter?: number | number[];
  /**
   * Which input maps each filter reads, when the source gives the table. Without it,
   * filters that read only some maps read a run of neighbouring maps.
   */
  table?: number[][];
  /** One bias per filter (`map`, the default), one per output unit (`unit`) or none. */
  bias?: 'map' | 'unit' | 'none';
  activation?: Activation;
}

export interface PoolLayer extends LayerBase {
  kind: 'pool';
  /** `subsample` averages and then scales by a trained coefficient and bias per map. */
  op: 'max' | 'average' | 'subsample';
  size: number;
  /** Defaults to the window size. */
  stride?: number;
  padding?: number;
  activation?: Activation;
}

/** Averages each feature map down to one value. */
export interface GlobalPoolLayer extends LayerBase {
  kind: 'global-pool';
}

export interface NormLayer extends LayerBase {
  kind: 'norm';
  op: 'batch' | 'layer' | 'local-response';
  /** Applied after normalizing, as in convolution, batch norm, ReLU. */
  activation?: Activation;
}

/** AlexNet's local response normalization: k, n, alpha and beta from the paper. */
export const LOCAL_RESPONSE = { k: 2, size: 5, alpha: 1e-4, beta: 0.75 } as const;

/** A lookup table from token IDs to vectors. It starts a new sequence. */
export interface EmbeddingLayer extends LayerBase {
  kind: 'embedding';
  vocab: number;
  width: number;
  /** Name of an earlier embedding whose table this one reuses. */
  shares?: string;
  positions?: { kind: 'sinusoidal' } | { kind: 'learned'; length: number };
}

export interface RecurrentLayer extends LayerBase {
  kind: 'recurrent';
  cell: 'lstm' | 'gru' | 'simple';
  units: number;
  /** Stacked layers. */
  layers: number;
  /** Name of the layer whose final state starts this one (a sequence-to-sequence decoder). */
  state?: string;
}

/** A stage of ResNet bottleneck blocks: 1×1, 3×3 and 1×1 convolutions around a shortcut. */
export interface ResidualStage extends LayerBase {
  kind: 'residual';
  blocks: number;
  /** Channels of the 3×3 convolution. */
  width: number;
  /** The last 1×1 convolution widens the output by this factor. */
  expansion: number;
  /** Stride of the first block. */
  stride: number;
}

export interface TransformerStack extends LayerBase {
  kind: 'transformer';
  role: 'encoder' | 'decoder';
  layers: number;
  heads: number;
  /** Width of the feed-forward layer. */
  ffn: number;
  /** Name of the encoder stack a decoder attends to. */
  attends?: string;
  /** `post` normalizes after each residual add, as the 2017 Transformer does. */
  norm: 'post' | 'pre';
}

export type NetworkLayer =
  | InputLayer
  | DenseLayer
  | ConvLayer
  | PoolLayer
  | GlobalPoolLayer
  | NormLayer
  | EmbeddingLayer
  | RecurrentLayer
  | ResidualStage
  | TransformerStack;

export interface NetworkSpec {
  layers: NetworkLayer[];
}

export type NetworkComponent =
  'embedding' | 'convolution' | 'dense' | 'recurrent' | 'attention' | 'mlp' | 'norm';

export const NETWORK_COMPONENTS: readonly NetworkComponent[] = [
  'embedding',
  'convolution',
  'dense',
  'recurrent',
  'attention',
  'mlp',
  'norm',
];

export interface LayerAnalysis {
  index: number;
  layer: NetworkLayer;
  /** Shape the layer reads, or null for layers that read token IDs or start the network. */
  input: number[] | null;
  /** [channels, height, width] for feature maps, [width] for vectors. */
  output: number[];
  /** True when the output is one vector per token of a sequence. */
  sequence: boolean;
  /** Trained parameters. */
  parameters: number;
  components: Partial<Record<NetworkComponent, number>>;
  /**
   * Weighted connections, biases included, counting a shared weight once for each unit
   * that uses it. Zero for layers without weights, null where the count is not defined.
   */
  connections: number | null;
}

export interface NetworkAnalysis {
  layers: LayerAnalysis[];
  total: number;
  components: Record<NetworkComponent, number>;
  /** Sum over the layers, or null when any weighted layer has no defined count. */
  connections: number | null;
}

const product = (shape: readonly number[]) => shape.reduce((total, size) => total * size, 1);

/** Output size of a sliding window along one axis. */
export function windowOutput(
  size: number,
  kernel: number,
  stride: number,
  padding: number,
): number {
  return Math.floor((size + 2 * padding - kernel) / stride) + 1;
}

function mapsOf(layer: NetworkLayer, input: number[] | null): [number, number, number] {
  if (!input || input.length !== 3) throw new Error(`${layer.name} needs feature maps as input`);
  return input as [number, number, number];
}

function widthOf(layer: NetworkLayer, input: number[] | null): number {
  if (!input || input.length !== 1) throw new Error(`${layer.name} needs a sequence as input`);
  return input[0]!;
}

/** How many input maps each filter reads. */
export function filterInputs(layer: ConvLayer, channels: number): number[] {
  const { filters, inputsPerFilter } = layer;
  if (layer.table) return inputMaps(layer, channels).map((maps) => maps.length);
  if (inputsPerFilter === undefined) {
    const share = channels / groupsOf(layer, channels);
    return Array.from({ length: filters }, () => share);
  }
  const each = Array.isArray(inputsPerFilter)
    ? inputsPerFilter
    : Array.from({ length: filters }, () => inputsPerFilter);
  if (each.length !== filters) {
    throw new Error(`${layer.name} lists inputs for ${each.length} filters`);
  }
  if (each.some((count) => count > channels)) {
    throw new Error(`${layer.name} reads more maps than its input has`);
  }
  return each;
}

function groupsOf(layer: ConvLayer, channels: number): number {
  const groups = layer.groups ?? 1;
  if (channels % groups !== 0 || layer.filters % groups !== 0) {
    throw new Error(`${layer.name} cannot split ${channels} maps into ${groups} groups`);
  }
  return groups;
}

/**
 * The input maps each filter reads: the layer's table, the filter's group, or a run of
 * neighbouring maps starting at the filter's own position when filters read only some.
 */
export function inputMaps(layer: ConvLayer, channels: number): number[][] {
  if (layer.table) {
    if (layer.table.length !== layer.filters) {
      throw new Error(`${layer.name} lists maps for ${layer.table.length} filters`);
    }
    for (const maps of layer.table) {
      if (maps.some((map) => map < 0 || map >= channels || !Number.isInteger(map))) {
        throw new Error(`${layer.name} reads a map its input does not have`);
      }
    }
    return layer.table;
  }
  if (layer.inputsPerFilter === undefined) {
    const groups = groupsOf(layer, channels);
    const share = channels / groups;
    const perGroup = layer.filters / groups;
    return Array.from({ length: layer.filters }, (_, filter) => {
      const start = Math.floor(filter / perGroup) * share;
      return Array.from({ length: share }, (_, offset) => start + offset);
    });
  }
  return filterInputs(layer, channels).map((count, filter) =>
    Array.from({ length: count }, (_, offset) => (filter + offset) % channels),
  );
}

/** Parameters of one bottleneck block, split into convolutions and batch norms. */
export function bottleneckCounts(
  stage: ResidualStage,
  input: number,
  first: boolean,
): { convolution: number; norm: number; projection: boolean } {
  const { width, expansion } = stage;
  const output = width * expansion;
  const projection = first && (stage.stride !== 1 || input !== output);
  let convolution = input * width + 9 * width * width + width * output;
  let norm = 2 * (width + width + output);
  if (projection) {
    convolution += input * output;
    norm += 2 * output;
  }
  return { convolution, norm, projection };
}

/** Parameters of one transformer layer, split into attention, feed-forward and norms. */
export function transformerLayerCounts(
  stack: TransformerStack,
  width: number,
): { attention: number; mlp: number; norm: number } {
  const attentions = stack.attends ? 2 : 1;
  return {
    attention: attentions * (4 * width * width + 4 * width),
    mlp: 2 * width * stack.ffn + stack.ffn + width,
    norm: (attentions + 1) * 2 * width,
  };
}

const RECURRENT_GATES = { lstm: 4, gru: 3, simple: 1 } as const;

function analyzeLayer(
  layer: NetworkLayer,
  input: number[] | null,
  shared: (name: string) => EmbeddingLayer,
): Omit<LayerAnalysis, 'index' | 'layer' | 'input'> {
  switch (layer.kind) {
    case 'input':
      return {
        output: layer.shape,
        sequence: false,
        parameters: 0,
        components: {},
        connections: 0,
      };

    case 'dense': {
      if (!input) throw new Error(`${layer.name} has no input`);
      const inputs = product(input);
      const bias = layer.bias ?? true;
      if (layer.shares) {
        const table = shared(layer.shares);
        if (table.width !== inputs || table.vocab !== layer.units) {
          throw new Error(`${layer.name} does not match the size of ${layer.shares}`);
        }
      }
      const weights = layer.fixed || layer.shares ? 0 : inputs * layer.units;
      const parameters = weights + (bias ? layer.units : 0);
      return {
        output: [layer.units],
        sequence: false,
        parameters,
        components: { dense: parameters },
        connections: layer.fixed ? null : layer.units * (inputs + (bias ? 1 : 0)),
      };
    }

    case 'conv': {
      const [channels, height, width] = mapsOf(layer, input);
      const stride = layer.stride ?? 1;
      const padding = layer.padding ?? 0;
      const outHeight = windowOutput(height, layer.kernel, stride, padding);
      const outWidth = windowOutput(width, layer.kernel, stride, padding);
      if (outHeight < 1 || outWidth < 1) throw new Error(`${layer.name} has no output units`);
      const reads = filterInputs(layer, channels);
      const area = layer.kernel * layer.kernel;
      const weights = reads.reduce((sum, maps) => sum + maps * area, 0);
      const bias = layer.bias ?? 'map';
      const positions = outHeight * outWidth;
      const biases =
        bias === 'map' ? layer.filters : bias === 'unit' ? layer.filters * positions : 0;
      return {
        output: [layer.filters, outHeight, outWidth],
        sequence: false,
        parameters: weights + biases,
        components: { convolution: weights + biases },
        connections: positions * (weights + (bias === 'none' ? 0 : layer.filters)),
      };
    }

    case 'pool': {
      const [channels, height, width] = mapsOf(layer, input);
      const stride = layer.stride ?? layer.size;
      const padding = layer.padding ?? 0;
      const output = [
        channels,
        windowOutput(height, layer.size, stride, padding),
        windowOutput(width, layer.size, stride, padding),
      ];
      const trained = layer.op === 'subsample';
      return {
        output,
        sequence: false,
        parameters: trained ? 2 * channels : 0,
        components: trained ? { convolution: 2 * channels } : {},
        connections: trained ? product(output) * (layer.size * layer.size + 1) : 0,
      };
    }

    case 'global-pool': {
      const [channels] = mapsOf(layer, input);
      return { output: [channels], sequence: false, parameters: 0, components: {}, connections: 0 };
    }

    case 'norm': {
      if (!input) throw new Error(`${layer.name} has no input`);
      const features = layer.op === 'batch' ? input[0]! : input[input.length - 1]!;
      const parameters = layer.op === 'local-response' ? 0 : 2 * features;
      return {
        output: input,
        sequence: input.length === 1,
        parameters,
        components: parameters ? { norm: parameters } : {},
        connections: parameters ? null : 0,
      };
    }

    case 'embedding': {
      const table = layer.shares ? 0 : layer.vocab * layer.width;
      const positions =
        layer.positions?.kind === 'learned' ? layer.positions.length * layer.width : 0;
      if (layer.shares) {
        const source = shared(layer.shares);
        if (source.vocab !== layer.vocab || source.width !== layer.width) {
          throw new Error(`${layer.name} does not match the size of ${layer.shares}`);
        }
      }
      return {
        output: [layer.width],
        sequence: true,
        parameters: table + positions,
        components: { embedding: table + positions },
        connections: null,
      };
    }

    case 'recurrent': {
      const gates = RECURRENT_GATES[layer.cell];
      let reads = widthOf(layer, input);
      let parameters = 0;
      for (let stacked = 0; stacked < layer.layers; stacked += 1) {
        parameters += gates * (layer.units * (reads + layer.units) + layer.units);
        reads = layer.units;
      }
      return {
        output: [layer.units],
        sequence: true,
        parameters,
        components: { recurrent: parameters },
        connections: null,
      };
    }

    case 'residual': {
      const [channels, height, width] = mapsOf(layer, input);
      let convolution = 0;
      let norm = 0;
      let reads = channels;
      for (let block = 0; block < layer.blocks; block += 1) {
        const counts = bottleneckCounts(layer, reads, block === 0);
        convolution += counts.convolution;
        norm += counts.norm;
        reads = layer.width * layer.expansion;
      }
      return {
        output: [
          layer.width * layer.expansion,
          windowOutput(height, 3, layer.stride, 1),
          windowOutput(width, 3, layer.stride, 1),
        ],
        sequence: false,
        parameters: convolution + norm,
        components: { convolution, norm },
        connections: null,
      };
    }

    case 'transformer': {
      const width = widthOf(layer, input);
      if (width % layer.heads !== 0) {
        throw new Error(`${layer.name} cannot split ${width} dimensions into ${layer.heads} heads`);
      }
      const counts = transformerLayerCounts(layer, width);
      const finalNorm = layer.norm === 'pre' ? 2 * width : 0;
      const components = {
        attention: counts.attention * layer.layers,
        mlp: counts.mlp * layer.layers,
        norm: counts.norm * layer.layers + finalNorm,
      };
      return {
        output: [width],
        sequence: true,
        parameters: components.attention + components.mlp + components.norm,
        components,
        connections: null,
      };
    }
  }
}

/** Works out each layer's shapes and parameters, following the layers in order. */
export function analyzeNetwork(spec: NetworkSpec): NetworkAnalysis {
  const byName = new Map<string, NetworkLayer>();
  const shared = (name: string): EmbeddingLayer => {
    const layer = byName.get(name);
    if (layer?.kind !== 'embedding') throw new Error(`No embedding named ${name}`);
    return layer;
  };

  const layers: LayerAnalysis[] = [];
  let previous: number[] | null = null;
  spec.layers.forEach((layer, index) => {
    const input = layer.kind === 'input' || layer.kind === 'embedding' ? null : previous;
    const result = analyzeLayer(layer, input, shared);
    layers.push({ index, layer, input, ...result });
    byName.set(layer.name, layer);
    previous = result.output;
  });

  const components = Object.fromEntries(NETWORK_COMPONENTS.map((name) => [name, 0])) as Record<
    NetworkComponent,
    number
  >;
  for (const entry of layers) {
    for (const [name, value] of Object.entries(entry.components)) {
      components[name as NetworkComponent] += value;
    }
  }
  const connections = layers.some((entry) => entry.connections === null)
    ? null
    : layers.reduce((sum, entry) => sum + (entry.connections ?? 0), 0);
  return {
    layers,
    total: layers.reduce((sum, entry) => sum + entry.parameters, 0),
    components,
    connections,
  };
}

/** "6 × 28 × 28" for feature maps, "84" for vectors. */
export function formatShape(shape: readonly number[]): string {
  return shape.map((size) => size.toLocaleString('en-US')).join(' × ');
}
