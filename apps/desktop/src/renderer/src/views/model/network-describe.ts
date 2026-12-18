import {
  bottleneckCounts,
  formatShape,
  transformerLayerCounts,
  type Activation,
  type CheckpointModule,
  type LayerAnalysis,
  type NetworkAnalysis,
  type NetworkComponent,
} from '@trainloss/models';
import { count } from '../../lib/format';
import type { DetailRow } from './describe';

export const NETWORK_COMPONENT_LABELS: Record<NetworkComponent | 'other', string> = {
  embedding: 'Embeddings',
  convolution: 'Convolutions',
  dense: 'Fully connected',
  recurrent: 'Recurrent',
  attention: 'Attention',
  mlp: 'Feed-forward',
  norm: 'Norms',
  other: 'Other',
};

const ACTIVATIONS: Record<Activation, string> = {
  threshold: 'Threshold',
  sigmoid: 'Sigmoid',
  tanh: 'tanh',
  'scaled-tanh': 'Scaled tanh, 1.7159 tanh(2x/3)',
  relu: 'ReLU',
  gelu: 'GELU',
  softmax: 'Softmax',
  rbf: 'Euclidean radial basis function',
  linear: 'None',
};

/** What kind of layer it is, in words. */
export function layerKind(entry: LayerAnalysis): string {
  const { layer } = entry;
  switch (layer.kind) {
    case 'input':
      return 'Input';
    case 'dense':
      if (layer.fixed) return 'Fixed random connections';
      if (layer.activation === 'rbf') return 'Radial basis function units';
      if (layer.shares) return 'Output layer with a shared matrix';
      return 'Fully connected';
    case 'conv':
      return 'Convolution';
    case 'pool':
      return layer.op === 'max'
        ? 'Max pooling'
        : layer.op === 'average'
          ? 'Average pooling'
          : 'Subsampling';
    case 'global-pool':
      return 'Global average pooling';
    case 'norm':
      return layer.op === 'batch'
        ? 'Batch normalization'
        : layer.op === 'layer'
          ? 'Layer normalization'
          : 'Local response normalization';
    case 'embedding':
      return layer.shares ? 'Embedding with a shared table' : 'Embedding';
    case 'recurrent':
      return layer.cell === 'lstm' ? 'LSTM' : layer.cell === 'gru' ? 'GRU' : 'Recurrent';
    case 'residual':
      return 'Residual bottleneck blocks';
    case 'transformer':
      return layer.role === 'encoder' ? 'Transformer encoder' : 'Transformer decoder';
  }
}

function shapeText(entry: LayerAnalysis, shape: number[]): string {
  if (entry.sequence && shape.length === 1) return `${count(shape[0]!)} per token`;
  if (shape.length === 3) {
    const [channels, height, width] = shape as [number, number, number];
    return `${count(channels)} ${channels === 1 ? 'map' : 'maps'} of ${height} × ${width}`;
  }
  return formatShape(shape);
}

/** The name shown when hovering a layer or one of its parts. */
export function networkTargetName(entry: LayerAnalysis, part: number | null): string {
  const { layer } = entry;
  if (part === null) return layer.name;
  if (layer.kind === 'residual') return `${layer.name}, block ${part + 1} of ${layer.blocks}`;
  if (layer.kind === 'transformer') return `${layer.name}, layer ${part + 1} of ${layer.layers}`;
  if (layer.kind === 'recurrent') return `${layer.name}, layer ${part + 1} of ${layer.layers}`;
  return layer.name;
}

/** Inspector rows for a layer, and for one of its parts when a part is selected. */
export function networkLayerRows(entry: LayerAnalysis, part: number | null): DetailRow[] {
  const { layer } = entry;
  const rows: DetailRow[] = [['Type', layerKind(entry)]];

  if (layer.kind === 'input') {
    rows.push(['Shape', formatShape(layer.shape)]);
    rows.push(['Holds', layer.description]);
    return rows;
  }
  if (layer.kind === 'embedding') {
    rows.push(['Vocabulary', count(layer.vocab)]);
    rows.push(['Width', count(layer.width)]);
    if (layer.shares) rows.push(['Table', `Shared with ${layer.shares}`]);
    if (layer.positions) {
      rows.push([
        'Positions',
        layer.positions.kind === 'sinusoidal'
          ? 'Sinusoidal, not trained'
          : `Learned, ${count(layer.positions.length)}`,
      ]);
    }
  } else if (entry.input) {
    rows.push(['Input', shapeText(entry, entry.input)]);
  }
  rows.push(['Output', shapeText(entry, entry.output)]);

  switch (layer.kind) {
    case 'dense':
      if (layer.shares) rows.push(['Weights', `The ${layer.shares} table`]);
      if (layer.bias === false) rows.push(['Bias', 'None']);
      break;
    case 'conv': {
      const stride = layer.stride ?? 1;
      const padding = layer.padding ?? 0;
      const window = [`${layer.kernel} × ${layer.kernel}`];
      if (stride !== 1) window.push(`stride ${stride}`);
      if (padding) window.push(`padding ${padding}`);
      rows.push(['Kernel', window.join(', ')]);
      rows.push(['Filters', count(layer.filters)]);
      const channels = entry.input?.[0] ?? 0;
      if (layer.table || Array.isArray(layer.inputsPerFilter)) {
        const reads = layer.table
          ? layer.table.map((maps) => maps.length)
          : (layer.inputsPerFilter as number[]);
        rows.push(['Each filter reads', `${Math.min(...reads)} to ${Math.max(...reads)} maps`]);
      } else if (layer.inputsPerFilter) {
        rows.push(['Each filter reads', `${layer.inputsPerFilter} of ${channels} maps`]);
      } else if (layer.groups && layer.groups > 1) {
        rows.push(['Groups', `${layer.groups}, of ${channels / layer.groups} input maps each`]);
      }
      const bias = layer.bias ?? 'map';
      rows.push([
        'Bias',
        bias === 'unit' ? 'One per unit' : bias === 'map' ? 'One per map' : 'None',
      ]);
      break;
    }
    case 'pool': {
      const stride = layer.stride ?? layer.size;
      rows.push([
        'Window',
        `${layer.size} × ${layer.size}${stride !== layer.size ? `, stride ${stride}` : ''}`,
      ]);
      break;
    }
    case 'recurrent':
      rows.push(['Layers', String(layer.layers)]);
      rows.push(['Units', count(layer.units)]);
      if (layer.state) rows.push(['Starts from', `The final state of ${layer.state}`]);
      break;
    case 'residual':
      rows.push(['Blocks', String(layer.blocks)]);
      rows.push([
        'Block',
        `1 × 1 to ${layer.width}, 3 × 3, 1 × 1 to ${layer.width * layer.expansion}`,
      ]);
      if (layer.stride !== 1) rows.push(['Stride', `${layer.stride}, in the first block`]);
      break;
    case 'transformer':
      rows.push(['Layers', String(layer.layers)]);
      rows.push(['Heads', String(layer.heads)]);
      rows.push(['Feed-forward width', count(layer.ffn)]);
      rows.push([
        'Norm',
        layer.norm === 'post' ? 'After each residual add' : 'Before each sublayer',
      ]);
      if (layer.attends) rows.push(['Attends to', layer.attends]);
      break;
    default:
      break;
  }

  if ('activation' in layer && layer.activation) {
    rows.push(['Activation', ACTIVATIONS[layer.activation]]);
  }
  rows.push(['Parameters', count(entry.parameters)]);
  if (entry.connections) rows.push(['Connections', count(entry.connections)]);
  rows.push(...partRows(entry, part));
  return rows;
}

function partRows(entry: LayerAnalysis, part: number | null): DetailRow[] {
  const { layer } = entry;
  if (part === null) return [];
  if (layer.kind === 'residual') {
    const output = layer.width * layer.expansion;
    const input = part === 0 ? (entry.input?.[0] ?? output) : output;
    const counts = bottleneckCounts(layer, input, part === 0);
    return [
      ['Selected', `Block ${part + 1} of ${layer.blocks}`],
      [
        'Shortcut',
        counts.projection
          ? `1 × 1 convolution${layer.stride !== 1 ? `, stride ${layer.stride}` : ''}`
          : 'Identity',
      ],
      ['Block parameters', count(counts.convolution + counts.norm)],
    ];
  }
  if (layer.kind === 'transformer') {
    const counts = transformerLayerCounts(layer, entry.output[0] ?? 0);
    return [
      ['Selected', `Layer ${part + 1} of ${layer.layers}`],
      ['Layer parameters', count(counts.attention + counts.mlp + counts.norm)],
    ];
  }
  if (layer.kind === 'recurrent') return [['Selected', `Layer ${part + 1} of ${layer.layers}`]];
  return [];
}

const ROLE_NAMES: Record<CheckpointModule['role'], string> = {
  embedding: 'Embedding',
  convolution: 'Convolution',
  dense: 'Linear',
  recurrent: 'Recurrent',
  norm: 'Normalization',
  other: 'Parameters',
};

/** Inspector rows for a module of a checkpoint read from its tensors. */
export function moduleRows(module: CheckpointModule): DetailRow[] {
  const rows: DetailRow[] = [['Type', ROLE_NAMES[module.role]]];
  if (module.part) rows.push(['Part of', module.part === 'attention' ? 'Attention' : 'MLP']);
  switch (module.role) {
    case 'convolution':
      rows.push(['Kernel', module.kernel.join(' × ')]);
      rows.push(['Channels', `${count(module.inputs)} in, ${count(module.outputs)} out`]);
      break;
    case 'dense':
      rows.push(['Features', `${count(module.inputs)} in, ${count(module.outputs)} out`]);
      break;
    case 'embedding':
      rows.push(['Rows', count(module.inputs)]);
      rows.push(['Width', count(module.outputs)]);
      break;
    case 'recurrent':
      if (module.recurrent) {
        const cell =
          module.recurrent.gates === 4 ? 'LSTM' : module.recurrent.gates === 3 ? 'GRU' : 'RNN';
        rows.push(['Cell', cell]);
        rows.push(['Layers', String(module.recurrent.layers)]);
        rows.push(['Units', count(module.recurrent.units)]);
      }
      break;
    case 'norm':
      rows.push(['Features', count(module.outputs)]);
      break;
    case 'other':
      break;
  }
  if (module.block) rows.push(['Block', module.block]);
  rows.push(['Parameters', count(module.parameters)]);
  return rows;
}

/**
 * Layer counts the way papers give them: weight layers for feed-forward networks (50 for
 * ResNet-50, 16 for VGG-16), and the depth of each stack for sequence models.
 */
export function layerCountRows(analysis: NetworkAnalysis): DetailRow[] {
  const stacks: DetailRow[] = [];
  let weighted = 0;
  for (const { layer } of analysis.layers) {
    if (layer.kind === 'recurrent' || layer.kind === 'transformer') {
      stacks.push([layer.name, `${layer.layers} layers`]);
    } else if (layer.kind === 'conv' || layer.kind === 'dense') {
      weighted += 1;
    } else if (layer.kind === 'pool' && layer.op === 'subsample') {
      weighted += 1;
    } else if (layer.kind === 'residual') {
      weighted += 3 * layer.blocks;
    }
  }
  return stacks.length ? stacks : [['Weight layers', String(weighted)]];
}
