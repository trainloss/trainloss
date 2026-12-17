import {
  activationLabel,
  attentionLabel,
  classifyTensor,
  layerCounts,
  type ArchitectureSpec,
  type TensorEntry,
} from '@trainloss/models';
import type { ElementTarget } from '@trainloss/viz';

export const count = (value: number) => value.toLocaleString('en-US');

/** Shows round token counts compactly and others in full. */
export function formatTokens(value: number): string {
  if (value % 1e12 === 0) return `${value / 1e12}T`;
  if (value % 1e9 === 0) return `${value / 1e9}B`;
  return count(value);
}

export function formatBytes(bytes: number): string {
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value >= 100 || unit === 0 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
}

const MATRIX_NAMES: Record<string, string> = {
  gate: 'gate projection',
  up: 'up projection',
  down: 'down projection',
};

export function targetName(target: ElementTarget, spec: ArchitectureSpec): string {
  const layer = `Layer ${target.layer}`;
  switch (target.kind) {
    case 'embedding':
      return 'Token embedding';
    case 'positions':
      return 'Position embedding';
    case 'output':
      return spec.stack === 'encoder' ? 'Pooler' : 'LM head';
    case 'final_norm':
      return 'Final norm';
    case 'stream':
      return 'Residual stream';
    case 'head':
      return `${layer}, attention head ${target.index}`;
    case 'kv':
      return `${layer}, key and value head ${target.index}`;
    case 'mlp':
      return `${layer}, MLP`;
    case 'mlp_matrix':
      return `${layer}, MLP ${MATRIX_NAMES[target.part ?? ''] ?? target.part}`;
    case 'norm':
      return `${layer}, ${target.part === 'attention' ? 'attention' : 'MLP'} norm`;
  }
}

export type DetailRow = [label: string, value: string];

const shape = (...dims: number[]) => dims.map(count).join(' × ');

function normName(spec: ArchitectureSpec) {
  return spec.norm === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm';
}

/** Facts about one element, computed from the specification. */
export function targetDetails(target: ElementTarget, spec: ArchitectureSpec): DetailRow[] {
  const { hiddenSize: h, headDim: d, intermediateSize: i } = spec;
  const perGroup = spec.heads / spec.kvHeads;
  const normParams = spec.norm === 'layernorm' && spec.bias.norm ? 2 * h : h;
  switch (target.kind) {
    case 'embedding':
      return [
        ['Shape', shape(spec.vocabSize, spec.embeddingSize)],
        ['Parameters', count(spec.vocabSize * spec.embeddingSize)],
        ['Shared with LM head', spec.tiedEmbeddings && spec.stack === 'decoder' ? 'Yes' : 'No'],
      ];
    case 'positions': {
      const rows = spec.contextLength + spec.positionOffset;
      return [
        ['Shape', shape(rows, h)],
        ['Parameters', count(rows * h)],
      ];
    }
    case 'output':
      if (spec.stack === 'encoder') {
        return [
          ['Shape', shape(h, h)],
          ['Parameters', count(h * h + h)],
        ];
      }
      return [
        ['Shape', shape(spec.vocabSize, spec.embeddingSize)],
        [
          'Parameters',
          spec.tiedEmbeddings
            ? 'Shared with the token embedding'
            : count(spec.vocabSize * spec.embeddingSize),
        ],
      ];
    case 'final_norm':
      return [
        ['Type', normName(spec)],
        ['Parameters', count(normParams)],
      ];
    case 'stream':
      return [
        ['Width', count(h)],
        ['Layers', count(spec.layers)],
      ];
    case 'head': {
      const window = spec.attentionWindows[target.layer ?? 0];
      const rows: DetailRow[] = [['Query', shape(h, d)]];
      if (spec.kvHeads === spec.heads) rows.push(['Key', shape(h, d)], ['Value', shape(h, d)]);
      else rows.push(['Key and value head', String(Math.floor((target.index ?? 0) / perGroup))]);
      rows.push(['Output', shape(d, h)]);
      rows.push(['Attention span', window ? `${count(window)} tokens` : 'All earlier tokens']);
      if (spec.stack === 'encoder') rows[rows.length - 1] = ['Attention span', 'All tokens'];
      return rows;
    }
    case 'kv': {
      const first = (target.index ?? 0) * perGroup;
      return [
        ['Key', shape(h, d)],
        ['Value', shape(h, d)],
        ['Query heads', `${first} to ${first + perGroup - 1}`],
      ];
    }
    case 'mlp':
      return [
        ['Units', count(i)],
        ['Activation', activationLabel(spec)],
        ['Parameters', count(layerCounts(spec).mlp)],
      ];
    case 'mlp_matrix':
      return [
        ['Shape', target.part === 'down' ? shape(i, h) : shape(h, i)],
        ['Parameters', count(h * i + (spec.bias.mlp ? (target.part === 'down' ? h : i) : 0))],
      ];
    case 'norm':
      return [
        ['Type', normName(spec)],
        ['Parameters', count(normParams)],
      ];
  }
}

/** Rows that summarize the whole model. */
export function specRows(spec: ArchitectureSpec): DetailRow[] {
  const position =
    spec.position === 'learned'
      ? 'Learned'
      : spec.position === 'rotary'
        ? spec.rotaryFraction < 1
          ? `Rotary, ${Math.round(spec.rotaryFraction * 100)}% of dimensions`
          : 'Rotary'
        : 'None';
  const placement = {
    pre: 'before each sublayer',
    post: 'after each residual add',
    output: 'on each sublayer output',
  };
  const windows = new Set(spec.attentionWindows.filter((value) => value !== null));
  const rows: DetailRow[] = [
    ['Type', `${spec.modelType}, ${spec.stack === 'encoder' ? 'encoder' : 'decoder'}`],
    ['Layers', count(spec.layers)],
    ['Hidden size', count(spec.hiddenSize)],
    ['Attention', attentionLabel(spec)],
    [
      'Heads',
      spec.kvHeads === spec.heads
        ? count(spec.heads)
        : `${count(spec.heads)} query, ${count(spec.kvHeads)} key and value`,
    ],
    ['Head size', count(spec.headDim)],
    ['MLP units', count(spec.intermediateSize)],
    ['Activation', activationLabel(spec)],
    ['Norm', `${normName(spec)}, ${placement[spec.normPlacement]}`],
    ['Positions', position],
    ['Context length', count(spec.contextLength)],
    ['Vocabulary', count(spec.vocabSize)],
  ];
  if (spec.stack === 'decoder') {
    rows.push(['LM head', spec.tiedEmbeddings ? 'Shares the token embedding' : 'Separate matrix']);
  }
  if (windows.size) {
    rows.push(['Local attention', `Window of ${[...windows].map(count).join(', ')} tokens`]);
  }
  if (spec.parallelResidual) rows.push(['Residual', 'Attention and MLP in parallel']);
  if (spec.qkNorm !== 'none') rows.push(['Query and key norm', 'Yes']);
  return rows;
}

/** Checkpoint tensors that belong to the selected element. */
export function tensorsFor<T extends TensorEntry>(
  target: ElementTarget,
  tensors: readonly T[],
  spec: ArchitectureSpec,
): T[] {
  return tensors.filter((tensor) => {
    const role = classifyTensor(tensor.name, spec);
    switch (target.kind) {
      case 'embedding':
        return role.role === 'token';
      case 'positions':
        return role.role === 'position';
      case 'output':
        return role.role === 'lm_head' || role.role === 'pooler';
      case 'final_norm':
        return role.role === 'final_norm';
      case 'head':
        return (
          role.layer === target.layer &&
          role.component === 'attention' &&
          role.role !== 'k' &&
          role.role !== 'v'
        );
      case 'kv':
        return (
          role.layer === target.layer &&
          (role.role === 'k' || role.role === 'v' || role.role === 'qkv')
        );
      case 'mlp':
        return role.layer === target.layer && role.component === 'mlp';
      case 'mlp_matrix':
        return (
          role.layer === target.layer &&
          role.component === 'mlp' &&
          (role.role === target.part || role.role === 'up_gate')
        );
      case 'norm':
        return (
          role.layer === target.layer &&
          role.role === (target.part === 'attention' ? 'attention_norm' : 'mlp_norm')
        );
      case 'stream':
        return false;
    }
  });
}
