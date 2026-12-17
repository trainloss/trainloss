import { layerCounts, type ArchitectureSpec } from '@trainloss/models';

/**
 * Positions for the architecture view, computed from the specification alone.
 *
 * The residual stream runs up the y axis. Each block holds a ring of attention heads
 * around the stream and, outside it, a ring of MLP units whose radius grows with the
 * MLP expansion ratio. Units are scene units; the stream has radius `BEAM_RADIUS`.
 */

export const BEAM_RADIUS = 0.1;
export const ATTENTION_RADIUS = 1;
export const KV_RADIUS = 0.62;
export const MLP_INNER_RADIUS = 1.4;
export const PLANE_SIZE = 3.4;

export interface HeadSlot {
  /** Query head index, or key/value head index for `kv` slots. */
  index: number;
  kind: 'query' | 'kv';
  /** Key/value group the head reads from. */
  group: number;
  angle: number;
  /** Arc length available to the plate, in radians. */
  span: number;
  /** Attention span, or null for full attention. */
  window: number | null;
}

export interface NormSlot {
  role: 'attention' | 'mlp';
  y: number;
  radius: number;
}

export interface BlockLayout {
  layer: number;
  /** Bottom of the block. */
  y: number;
  height: number;
  attention: { y: number; heads: HeadSlot[]; params: number };
  mlp: {
    y: number;
    innerRadius: number;
    outerRadius: number;
    /** One ring per matrix: gate and up (or up alone), then down. */
    matrices: ('gate' | 'up' | 'down')[];
    params: number;
  };
  norms: NormSlot[];
  params: number;
}

export interface TowerLayout {
  blocks: BlockLayout[];
  embedding: { y: number; params: number };
  positions: { y: number; params: number } | null;
  finalNorm: { y: number } | null;
  output: { y: number; tied: boolean; kind: 'lm_head' | 'pooler' };
  /** Rotary embeddings rotate this share of each head's dimensions. */
  rotaryFraction: number;
  parallelResidual: boolean;
  top: number;
  bottom: number;
}

export interface LayoutOptions {
  /** Distance between the starts of consecutive blocks. A block is 0.7 units long. */
  spacing?: number;
}

/** Spreads query heads into groups that share a key/value head. */
export function headSlots(spec: ArchitectureSpec, window: number | null): HeadSlot[] {
  const { heads, kvHeads } = spec;
  const perGroup = Math.max(1, Math.round(heads / kvHeads));
  const grouped = kvHeads < heads;
  // Leave a small gap between groups so they read as clusters.
  const groupGap = grouped ? 0.35 : 0;
  const unit = (2 * Math.PI) / (heads + groupGap * kvHeads);
  const slots: HeadSlot[] = [];
  let angle = unit / 2;
  for (let head = 0; head < heads; head += 1) {
    const group = Math.min(kvHeads - 1, Math.floor(head / perGroup));
    if (grouped && head > 0 && head % perGroup === 0) angle += groupGap * unit;
    slots.push({ index: head, kind: 'query', group, angle, span: unit, window });
    angle += unit;
  }
  if (grouped) {
    for (let group = 0; group < kvHeads; group += 1) {
      const members = slots.filter((slot) => slot.kind === 'query' && slot.group === group);
      const center = members.reduce((sum, slot) => sum + slot.angle, 0) / members.length;
      slots.push({
        index: group,
        kind: 'kv',
        group,
        angle: center,
        span: unit * members.length,
        window,
      });
    }
  }
  return slots;
}

export function mlpOuterRadius(spec: ArchitectureSpec): number {
  const ratio = spec.intermediateSize / spec.hiddenSize;
  return MLP_INNER_RADIUS + Math.min(1.8, Math.max(0.3, 0.32 * ratio));
}

export function towerLayout(spec: ArchitectureSpec, options: LayoutOptions = {}): TowerLayout {
  const spacing = options.spacing ?? 0.8;
  const counts = layerCounts(spec);
  const embeddingY = 0;
  const firstBlock = 0.6;
  const outerRadius = mlpOuterRadius(spec);
  const matrices: ('gate' | 'up' | 'down')[] =
    spec.mlp === 'gated' ? ['gate', 'up', 'down'] : ['up', 'down'];

  const blocks: BlockLayout[] = [];
  for (let layer = 0; layer < spec.layers; layer += 1) {
    const y = firstBlock + layer * spacing;
    const attentionY = spec.parallelResidual ? y + 0.35 : y + 0.2;
    const mlpY = spec.parallelResidual ? y + 0.35 : y + 0.5;

    const norms: NormSlot[] = [];
    const offset = 0.1;
    if (spec.normPlacement === 'pre') {
      norms.push({ role: 'attention', y: attentionY - offset, radius: 0.22 });
      if (!spec.parallelResidual) norms.push({ role: 'mlp', y: mlpY - offset, radius: 0.22 });
    } else if (spec.normPlacement === 'post') {
      norms.push({ role: 'attention', y: attentionY + offset, radius: 0.22 });
      norms.push({ role: 'mlp', y: mlpY + offset, radius: 0.22 });
    } else {
      // Normalizes each sublayer's output before it joins the stream.
      norms.push({ role: 'attention', y: attentionY + 0.07, radius: 0.42 });
      norms.push({ role: 'mlp', y: mlpY + 0.07, radius: 0.42 });
    }

    blocks.push({
      layer,
      y,
      height: 0.7,
      attention: {
        y: attentionY,
        heads: headSlots(spec, spec.attentionWindows[layer] ?? null),
        params: counts.attention,
      },
      mlp: {
        y: mlpY,
        innerRadius: MLP_INNER_RADIUS,
        outerRadius,
        matrices,
        params: counts.mlp,
      },
      norms,
      params: counts.attention + counts.mlp + counts.norm,
    });
  }

  const lastTop = blocks.length ? (blocks[blocks.length - 1]?.y ?? 0) + 0.7 : firstBlock;
  const finalNorm = spec.finalNorm ? { y: lastTop + 0.15 } : null;
  const outputY = lastTop + 0.6;
  const learnedPositions = spec.position === 'learned';

  return {
    blocks,
    embedding: { y: embeddingY, params: spec.vocabSize * spec.embeddingSize },
    positions: learnedPositions
      ? {
          y: embeddingY - 0.35,
          params: (spec.contextLength + spec.positionOffset) * spec.hiddenSize,
        }
      : null,
    finalNorm,
    output:
      spec.stack === 'encoder'
        ? { y: outputY, tied: false, kind: 'pooler' }
        : { y: outputY, tied: spec.tiedEmbeddings, kind: 'lm_head' },
    rotaryFraction: spec.position === 'rotary' ? spec.rotaryFraction : 0,
    parallelResidual: spec.parallelResidual,
    top: outputY + 0.2,
    bottom: learnedPositions ? embeddingY - 0.45 : embeddingY - 0.1,
  };
}
