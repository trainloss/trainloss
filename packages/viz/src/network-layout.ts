import type {
  CheckpointModule,
  CheckpointNetwork,
  LayerAnalysis,
  NetworkAnalysis,
} from '@trainloss/models';

/**
 * Places the parts of a layered network in space. The input is at the left and data
 * flows along +x; y is up. The result is plain geometry, which `NetworkModel` draws.
 */

export type Tone =
  | 'input'
  | 'conv'
  | 'pool'
  | 'dense'
  | 'fixed'
  | 'embedding'
  | 'recurrent'
  | 'attention'
  | 'cross'
  | 'mlp'
  | 'norm'
  | 'link'
  | 'other';

export type Vec3 = [number, number, number];

/** A thin translucent box. `angle` turns it about the x axis. */
export interface Sheet {
  center: Vec3;
  size: Vec3;
  angle: number;
  tone: Tone;
  layer: number;
  part: number | null;
  dim: boolean;
}

export interface PointSet {
  positions: number[];
  tone: Tone;
  layer: number;
  part: number | null;
  size: number;
}

export interface Segment {
  a: Vec3;
  b: Vec3;
  tone: Tone;
  layer: number;
  part: number | null;
  /** Connections between layers are drawn fainter than the structure of a layer. */
  faint: boolean;
  dashed: boolean;
}

/** An invisible box the pointer can hit. */
export interface Hit {
  center: Vec3;
  size: Vec3;
  layer: number;
  part: number | null;
}

export interface Label {
  text: string;
  position: Vec3;
  kind: 'layer' | 'group';
  layer: number | null;
  /** For a group's name, the left and right of the layers it names. */
  span?: [number, number];
}

export interface NetworkLayout {
  sheets: Sheet[];
  points: PointSet[];
  segments: Segment[];
  hits: Hit[];
  labels: Label[];
  /** Center of each layer along x. */
  centers: number[];
}

const GAP = 1.0;
const GROUP_GAP = 1.8;
const SHEET = 0.016;
const MAX_SHEETS = 16;
const MAX_POINTS = 1024;
const MAX_LINKS_PER_SIDE = 24;

/** Side of a feature map: the square root keeps 224 × 224 images and 1 × 1 maps both visible. */
export const mapSide = (size: number) => 0.35 + 0.2 * Math.sqrt(Math.max(size, 1));
/** Thickness of a stack of feature maps. */
export const stackDepth = (channels: number) => 0.1 + 0.16 * Math.log2(Math.max(channels, 1));
/** Height of a column or square of units. */
export const unitSpan = (units: number) =>
  Math.min(3.4, Math.max(0.6, 0.5 + 0.24 * Math.log2(Math.max(units, 1))));

class Builder {
  readonly layout: NetworkLayout = {
    sheets: [],
    points: [],
    segments: [],
    hits: [],
    labels: [],
    centers: [],
  };

  sheet(
    center: Vec3,
    size: Vec3,
    tone: Tone,
    layer: number,
    options: { angle?: number; part?: number | null; dim?: boolean } = {},
  ): void {
    this.layout.sheets.push({
      center,
      size,
      tone,
      layer,
      angle: options.angle ?? 0,
      part: options.part ?? null,
      dim: options.dim ?? false,
    });
  }

  points(positions: number[], tone: Tone, layer: number, size: number, part: number | null = null) {
    if (positions.length) this.layout.points.push({ positions, tone, layer, part, size });
  }

  line(
    a: Vec3,
    b: Vec3,
    tone: Tone,
    layer: number,
    options: { part?: number | null; faint?: boolean; dashed?: boolean } = {},
  ): void {
    this.layout.segments.push({
      a,
      b,
      tone,
      layer,
      part: options.part ?? null,
      faint: options.faint ?? false,
      dashed: options.dashed ?? false,
    });
  }

  /** A circle in the y-z plane. */
  circle(x: number, radius: number, tone: Tone, layer: number, part: number | null = null): void {
    const segments = 64;
    for (let i = 0; i < segments; i += 1) {
      const a = (i / segments) * Math.PI * 2;
      const b = ((i + 1) / segments) * Math.PI * 2;
      this.line(
        [x, Math.cos(a) * radius, Math.sin(a) * radius],
        [x, Math.cos(b) * radius, Math.sin(b) * radius],
        tone,
        layer,
        { part },
      );
    }
  }

  /** A curve in the x-y plane from `a` to `b` that rises `height` above the higher end. */
  arc(
    a: Vec3,
    b: Vec3,
    height: number,
    tone: Tone,
    layer: number,
    options: { part?: number | null; dashed?: boolean; faint?: boolean } = {},
  ): void {
    const steps = 24;
    const top = Math.max(a[1], b[1]) + height;
    let previous: Vec3 = a;
    for (let i = 1; i <= steps; i += 1) {
      const t = i / steps;
      // A quadratic Bezier with its control point above the middle.
      const controlY = 2 * top - (a[1] + b[1]) / 2;
      const x = a[0] + (b[0] - a[0]) * t;
      const y = (1 - t) * (1 - t) * a[1] + 2 * (1 - t) * t * controlY + t * t * b[1];
      const z = a[2] + (b[2] - a[2]) * t;
      const point: Vec3 = [x, y, z];
      this.line(previous, point, tone, layer, options);
      previous = point;
    }
  }

  hit(center: Vec3, size: Vec3, layer: number, part: number | null = null): void {
    this.layout.hits.push({ center, size, layer, part });
  }

  label(
    text: string,
    position: Vec3,
    kind: 'layer' | 'group',
    layer: number | null,
    span?: [number, number],
  ): void {
    this.layout.labels.push(
      span ? { text, position, kind, layer, span } : { text, position, kind, layer },
    );
  }
}

/** Unit positions for `count` units at `x`: a column when few, a square when many. */
export function unitPositions(count: number, x: number, span: number): Vec3[] {
  const shown = Math.min(count, MAX_POINTS);
  if (shown <= 48) {
    if (shown === 1) return [[x, 0, 0]];
    return Array.from({ length: shown }, (_, i) => [x, span / 2 - (i / (shown - 1)) * span, 0]);
  }
  const columns = Math.ceil(Math.sqrt(shown));
  const rows = Math.ceil(shown / columns);
  const step = span / Math.max(columns, rows);
  const positions: Vec3[] = [];
  for (let i = 0; i < shown; i += 1) {
    const row = Math.floor(i / columns);
    const column = i % columns;
    positions.push([x, ((rows - 1) / 2 - row) * step, (column - (columns - 1) / 2) * step]);
  }
  return positions;
}

/** Evenly spread picks of at most `limit` items. */
function sample<T>(items: T[], limit: number): T[] {
  if (items.length <= limit) return items;
  return Array.from({ length: limit }, (_, i) => items[Math.floor((i * items.length) / limit)]!);
}

/** A repeatable pseudo-random sequence, so random wiring looks the same every time. */
function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

/** Where a drawn layer ended up, for the layers after it to connect to. */
interface Placed {
  left: number;
  right: number;
  /** Half the height of the layer. */
  half: number;
  form: 'maps' | 'units' | 'sequence';
  /** Feature maps: the side lengths and the x of the first and last sheet. */
  maps?: {
    height: number;
    width: number;
    sideY: number;
    sideZ: number;
    first: number;
    last: number;
  };
  units?: Vec3[];
  /** Sequence layers: where links into and out of the layer attach. */
  tops?: Vec3[];
}

function flatten(points: Vec3[]): number[] {
  return points.flat();
}

function drawMaps(
  b: Builder,
  index: number,
  left: number,
  shape: number[],
  tone: Tone,
  options: { sheets?: number; depth?: number; part?: number | null } = {},
): Placed {
  const [channels = 1, height = 1, width = 1] = shape;
  const sideY = mapSide(height);
  const sideZ = mapSide(width);
  const depth = options.depth ?? stackDepth(channels);
  const sheets = Math.max(1, Math.min(channels, options.sheets ?? MAX_SHEETS));
  for (let i = 0; i < sheets; i += 1) {
    const x = left + (sheets === 1 ? depth / 2 : (i / (sheets - 1)) * depth);
    b.sheet([x, 0, 0], [SHEET, sideY, sideZ], tone, index, { part: options.part ?? null });
  }
  const first = left + (sheets === 1 ? depth / 2 : 0);
  const last = left + (sheets === 1 ? depth / 2 : depth);
  return {
    left,
    right: left + depth,
    half: sideY / 2,
    form: 'maps',
    maps: { height, width, sideY, sideZ, first, last },
  };
}

/** Lines from a window on the previous maps to one unit on the next: the receptive field. */
function receptiveField(b: Builder, index: number, from: Placed, to: Placed, window: number) {
  if (!from.maps || !to.maps) return;
  const source = from.maps;
  const ky = Math.min(source.sideY, (source.sideY * window) / source.height);
  const kz = Math.min(source.sideZ, (source.sideZ * window) / source.width);
  const cy = source.sideY / 2 - ky / 2 - source.sideY * 0.12;
  const cz = source.sideZ / 2 - kz / 2 - source.sideZ * 0.12;
  const corners: Vec3[] = [
    [source.last, cy + ky / 2, cz + kz / 2],
    [source.last, cy + ky / 2, cz - kz / 2],
    [source.last, cy - ky / 2, cz - kz / 2],
    [source.last, cy - ky / 2, cz + kz / 2],
  ];
  const target: Vec3 = [
    to.maps.first,
    (cy / source.sideY) * to.maps.sideY,
    (cz / source.sideZ) * to.maps.sideZ,
  ];
  corners.forEach((corner, i) => {
    b.line(corner, corners[(i + 1) % 4]!, 'link', index);
    b.line(corner, target, 'link', index, { faint: true });
  });
}

/** Four lines from the corners of the previous layer to the corners of this one. */
function funnel(b: Builder, index: number, from: Placed, to: Placed, toHalf: number) {
  const fromY = from.maps ? from.maps.sideY / 2 : from.half;
  const fromZ = from.maps ? from.maps.sideZ / 2 : from.form === 'sequence' ? 0 : from.half;
  const fromX = from.maps ? from.maps.last : from.right;
  const toZ = to.units && to.units.length <= 48 ? 0 : toHalf;
  for (const [sy, sz] of [
    [1, 1],
    [1, -1],
    [-1, -1],
    [-1, 1],
  ] as const) {
    b.line([fromX, sy * fromY, sz * fromZ], [to.left, sy * toHalf, sz * toZ], 'link', index, {
      faint: true,
    });
  }
}

function drawUnits(
  b: Builder,
  index: number,
  left: number,
  count: number,
  tone: Tone,
  previous: Placed | null,
  options: { fixed?: boolean } = {},
): Placed {
  const span = unitSpan(count);
  const x = left + 0.15;
  const units = unitPositions(count, x, span);
  b.points(flatten(units), tone, index, units.length > 200 ? 0.035 : 0.06);
  const placed: Placed = { left, right: left + 0.3, half: span / 2, form: 'units', units };
  b.hit([x, 0, 0], [0.3, span + 0.1, units.length <= 48 ? 0.3 : span + 0.1], index);

  if (previous?.units) {
    const from = sample(previous.units, MAX_LINKS_PER_SIDE);
    const to = sample(units, MAX_LINKS_PER_SIDE);
    if (options.fixed) {
      // Random wiring: each unit reads a few units chosen at random.
      const next = random(index + 1);
      for (const target of to) {
        for (let k = 0; k < 3; k += 1) {
          const source = previous.units[Math.floor(next() * previous.units.length)]!;
          b.line(source, target, 'link', index, { faint: true });
        }
      }
    } else {
      for (const source of from)
        for (const target of to) b.line(source, target, 'link', index, { faint: true });
    }
  } else if (previous) {
    funnel(b, index, previous, placed, span / 2);
  }
  return placed;
}

function drawEmbedding(b: Builder, entry: LayerAnalysis, left: number): Placed {
  const layer = entry.layer;
  if (layer.kind !== 'embedding') throw new Error('Not an embedding');
  const side = 1.2 + 0.25 * Math.log2(layer.vocab / 1000 + 1);
  const x = left + 0.1;
  const dim = Boolean(layer.shares);
  b.sheet([x, 0, 0], [0.03, side, side], 'embedding', entry.index, { dim });
  const grid = 16;
  const positions: number[] = [];
  for (let i = 0; i < grid; i += 1) {
    for (let j = 0; j < grid; j += 1) {
      positions.push(x, ((i + 0.5) / grid - 0.5) * side, ((j + 0.5) / grid - 0.5) * side);
    }
  }
  b.points(positions, 'embedding', entry.index, 0.03);
  b.hit([x, 0, 0], [0.3, side, side], entry.index);
  return { left, right: left + 0.2, half: side / 2, form: 'sequence', tops: [[x, side / 2, 0]] };
}

function drawRecurrent(b: Builder, entry: LayerAnalysis, left: number): Placed {
  const layer = entry.layer;
  if (layer.kind !== 'recurrent') throw new Error('Not a recurrent layer');
  const radius = 0.6 + 0.12 * Math.log2(layer.units);
  const pitch = 0.6;
  const tops: Vec3[] = [];
  for (let stacked = 0; stacked < layer.layers; stacked += 1) {
    const x = left + 0.2 + stacked * pitch;
    b.circle(x, radius, 'recurrent', entry.index, stacked);
    const units: number[] = [];
    for (let i = 0; i < 64; i += 1) {
      const angle = (i / 64) * Math.PI * 2;
      units.push(x, Math.cos(angle) * radius, Math.sin(angle) * radius);
    }
    b.points(units, 'recurrent', entry.index, 0.05, stacked);
    // The loop above each layer: its state feeds back into the next time step.
    const loop = 0.22;
    for (let i = 0; i < 20; i += 1) {
      const a = (i / 20) * Math.PI * 1.7 - Math.PI * 0.35;
      const c = ((i + 1) / 20) * Math.PI * 1.7 - Math.PI * 0.35;
      b.line(
        [x + Math.cos(a) * loop, radius + loop + Math.sin(a) * loop, 0],
        [x + Math.cos(c) * loop, radius + loop + Math.sin(c) * loop, 0],
        'recurrent',
        entry.index,
        { part: stacked },
      );
    }
    b.hit([x, 0, 0], [pitch * 0.9, radius * 2, radius * 2], entry.index, stacked);
    tops.push([x, radius + loop * 2, 0]);
  }
  const right = left + 0.4 + (layer.layers - 1) * pitch;
  b.line([left, 0, 0], [right, 0, 0], 'recurrent', entry.index);
  return { left, right, half: radius + 0.44, form: 'sequence', tops };
}

function drawResidual(b: Builder, entry: LayerAnalysis, left: number, previous: Placed | null) {
  const layer = entry.layer;
  if (layer.kind !== 'residual') throw new Error('Not a residual stage');
  const [, height = 1, width = 1] = entry.output;
  const output = layer.width * layer.expansion;
  const sideY = mapSide(height);
  const sideZ = mapSide(width);
  let x = left;
  let first: Placed | null = null;
  let last: Placed | null = null;
  const arcs: { from: number; to: number; projection: boolean; block: number }[] = [];
  const inputChannels = entry.input?.[0] ?? output;
  for (let block = 0; block < layer.blocks; block += 1) {
    const start = x;
    const reduce = drawMaps(b, entry.index, x, [layer.width, height, width], 'conv', {
      sheets: 2,
      depth: 0.15,
      part: block,
    });
    const spatial = drawMaps(
      b,
      entry.index,
      reduce.right + 0.12,
      [layer.width, height, width],
      'conv',
      {
        sheets: 2,
        depth: 0.15,
        part: block,
      },
    );
    const expand = drawMaps(b, entry.index, spatial.right + 0.12, [output, height, width], 'conv', {
      sheets: 5,
      depth: 0.45,
      part: block,
    });
    first ??= reduce;
    last = expand;
    b.hit(
      [(start + expand.right) / 2, 0, 0],
      [expand.right - start, sideY, sideZ],
      entry.index,
      block,
    );
    // The first block's shortcut is a 1 × 1 convolution when the shape changes.
    const projection = block === 0 && (layer.stride !== 1 || inputChannels !== output);
    arcs.push({ from: start, to: expand.right, projection, block });
    x = expand.right + 0.3;
  }
  for (const arc of arcs) {
    b.arc(
      [arc.from, sideY / 2 + 0.08, 0],
      [arc.to, sideY / 2 + 0.08, 0],
      0.4,
      arc.projection ? 'conv' : 'link',
      entry.index,
      { part: arc.block },
    );
  }
  if (previous?.maps && first) receptiveField(b, entry.index, previous, first, 1);
  return {
    left,
    right: last ? last.right : left,
    half: sideY / 2 + 0.5,
    form: 'maps' as const,
    maps: last?.maps
      ? { ...last.maps, first: first?.maps?.first ?? left }
      : { height, width, sideY, sideZ, first: left, last: left },
  };
}

function drawTransformer(b: Builder, entry: LayerAnalysis, left: number): Placed {
  const layer = entry.layer;
  if (layer.kind !== 'transformer') throw new Error('Not a transformer stack');
  const cross = Boolean(layer.attends);
  const pitch = cross ? 1.5 : 1.05;
  const radius = 0.95;
  const tops: Vec3[] = [];
  const ring = (x: number, tone: Tone, part: number) => {
    for (let head = 0; head < layer.heads; head += 1) {
      const angle = (head / layer.heads) * Math.PI * 2;
      const chord = 2 * radius * Math.sin(Math.PI / layer.heads);
      b.sheet(
        [x, Math.cos(angle) * radius, Math.sin(angle) * radius],
        [0.03, 0.18, chord * 0.72],
        tone,
        entry.index,
        { angle, part },
      );
    }
  };
  for (let index = 0; index < layer.layers; index += 1) {
    const x = left + 0.2 + index * pitch;
    ring(x, 'attention', index);
    b.circle(x + 0.18, radius + 0.08, 'norm', entry.index, index);
    let next = x + 0.4;
    if (cross) {
      ring(next, 'cross', index);
      tops.push([next, radius + 0.1, 0]);
      b.circle(next + 0.18, radius + 0.08, 'norm', entry.index, index);
      next += 0.4;
    } else {
      tops.push([x, radius + 0.1, 0]);
    }
    const ffn: number[] = [];
    for (let i = 0; i < 72; i += 1) {
      const angle = (i / 72) * Math.PI * 2;
      const band = 1.25 + ((i * 0.618034) % 1) * 0.4;
      ffn.push(next, Math.cos(angle) * band, Math.sin(angle) * band);
    }
    b.points(ffn, 'mlp', entry.index, 0.045, index);
    b.circle(next + 0.18, radius + 0.08, 'norm', entry.index, index);
    b.hit([(x + next + 0.2) / 2, 0, 0], [next + 0.3 - x, 3.4, 3.4], entry.index, index);
  }
  const right = left + 0.4 + (layer.layers - 1) * pitch + (cross ? 0.8 : 0.4);
  b.line([left, 0, 0], [right, 0, 0], 'link', entry.index);
  return { left, right, half: 1.7, form: 'sequence', tops };
}

/** Lays out a network described layer by layer, such as the built-in landmarks. */
export function sequenceLayout(analysis: NetworkAnalysis): NetworkLayout {
  const b = new Builder();
  const placed: Placed[] = [];
  const byName = new Map<string, Placed>();
  let cursor = 0;
  let previous: Placed | null = null;
  let lowest = 0;

  analysis.layers.forEach((entry, index) => {
    const { layer } = entry;
    let result: Placed;
    switch (layer.kind) {
      case 'input':
        if (layer.shape.length === 3) {
          const [channels = 1, height = 1, width = 1] = layer.shape;
          const sheets = Math.min(channels, 4);
          result = drawMaps(b, index, cursor, layer.shape, 'input', {
            sheets,
            depth: (sheets - 1) * 0.14,
          });
          const gridY = Math.min(height, 24);
          const gridZ = Math.min(width, 24);
          const { sideY, sideZ, first } = result.maps!;
          const points: number[] = [];
          for (let i = 0; i < gridY; i += 1) {
            for (let j = 0; j < gridZ; j += 1) {
              points.push(
                first - 0.01,
                ((i + 0.5) / gridY - 0.5) * sideY,
                ((j + 0.5) / gridZ - 0.5) * sideZ,
              );
            }
          }
          b.points(points, 'input', index, 0.035);
          // Dense layers that read the image connect to these points.
          result.units = [];
          for (let i = 0; i < points.length; i += 3) {
            result.units.push([points[i]!, points[i + 1]!, points[i + 2]!]);
          }
          b.hit(
            [(result.left + result.right) / 2, 0, 0],
            [Math.max(0.3, result.right - result.left), sideY, sideZ],
            index,
          );
        } else {
          result = drawUnits(b, index, cursor, layer.shape[0] ?? 1, 'input', null);
        }
        break;

      case 'conv':
      case 'pool': {
        result = drawMaps(b, index, cursor, entry.output, layer.kind === 'conv' ? 'conv' : 'pool');
        const { sideY, sideZ } = result.maps!;
        b.hit(
          [(result.left + result.right) / 2, 0, 0],
          [Math.max(0.3, result.right - result.left), sideY, sideZ],
          index,
        );
        if (previous) {
          const window = layer.kind === 'conv' ? layer.kernel : layer.size;
          receptiveField(b, index, previous, result, window);
        }
        break;
      }

      case 'norm': {
        if (previous?.maps) {
          const { sideY, sideZ } = previous.maps;
          result = drawMaps(b, index, cursor, entry.output, 'norm', { sheets: 1, depth: 0.06 });
          b.hit([cursor + 0.03, 0, 0], [0.3, sideY, sideZ], index);
        } else {
          const radius = previous?.half ?? 1;
          b.circle(cursor + 0.1, radius, 'norm', index);
          b.hit([cursor + 0.1, 0, 0], [0.3, radius * 2, radius * 2], index);
          result = {
            left: cursor,
            right: cursor + 0.2,
            half: radius,
            form: previous?.form ?? 'units',
          };
        }
        break;
      }

      case 'global-pool':
        result = drawUnits(b, index, cursor, entry.output[0] ?? 1, 'pool', previous);
        break;

      case 'dense':
        result = drawUnits(
          b,
          index,
          cursor,
          layer.units,
          layer.fixed ? 'fixed' : 'dense',
          previous?.form === 'sequence' ? null : previous,
          { fixed: layer.fixed },
        );
        if (previous?.form === 'sequence') funnel(b, index, previous, result, result.half);
        break;

      case 'embedding':
        result = drawEmbedding(b, entry, cursor);
        break;

      case 'recurrent':
        result = drawRecurrent(b, entry, cursor);
        break;

      case 'residual':
        result = drawResidual(b, entry, cursor, previous);
        break;

      case 'transformer':
        result = drawTransformer(b, entry, cursor);
        break;
    }

    // Sequence layers pass vectors along a stream through their centers.
    if (previous?.form === 'sequence' && result.form === 'sequence' && layer.kind !== 'embedding') {
      b.line([previous.right, 0, 0], [result.left, 0, 0], 'link', index);
    }

    placed.push(result);
    byName.set(layer.name, result);
    b.layout.centers.push((result.left + result.right) / 2);
    lowest = Math.max(lowest, result.half);
    previous = result;
    const next = analysis.layers[index + 1]?.layer;
    const changesGroup = next && next.group !== layer.group;
    cursor = result.right + (changesGroup ? GROUP_GAP : GAP);
  });

  // Links that skip ahead: a decoder's start state and its attention to the encoder,
  // and tables shared between embeddings and the output layer.
  const below = -lowest - 1.1;
  analysis.layers.forEach((entry, index) => {
    const { layer } = entry;
    const here = placed[index]!;
    if (layer.kind === 'recurrent' && layer.state) {
      const source = byName.get(layer.state);
      const from = source?.tops?.[source.tops.length - 1];
      const to = here.tops?.[0];
      if (from && to) b.arc(from, to, 0.8, 'link', index, { dashed: true });
    }
    if (layer.kind === 'transformer' && layer.attends) {
      const source = byName.get(layer.attends);
      const from = source?.tops?.[source.tops.length - 1];
      for (const [part, to] of (here.tops ?? []).entries()) {
        if (from) b.arc(from, to, 0.5 + part * 0.08, 'cross', index, { part, dashed: true });
      }
    }
    const shares = layer.kind === 'embedding' || layer.kind === 'dense' ? layer.shares : undefined;
    if (shares) {
      const source = byName.get(shares);
      if (source) {
        const fromX = (source.left + source.right) / 2;
        const toX = (here.left + here.right) / 2;
        const path: Vec3[] = [
          [fromX, -source.half - 0.15, 0],
          [fromX, below, 0],
          [toX, below, 0],
          [toX, -here.half - 0.15, 0],
        ];
        for (let i = 0; i < path.length - 1; i += 1) {
          b.line(path[i]!, path[i + 1]!, 'embedding', index, { dashed: true });
        }
      }
    }
  });

  // Names under each layer, staggered where neighbors are close, and section names above.
  let lastLabel = Number.NEGATIVE_INFINITY;
  let staggered = false;
  analysis.layers.forEach((entry, index) => {
    const here = placed[index]!;
    const center = b.layout.centers[index]!;
    staggered = !staggered && center - lastLabel < 1.25;
    b.label(
      entry.layer.name,
      [center, -here.half - 0.45 - (staggered ? 0.42 : 0), 0],
      'layer',
      index,
    );
    lastLabel = center;
  });
  let start = 0;
  analysis.layers.forEach((entry, index) => {
    const next = analysis.layers[index + 1];
    if (next && next.layer.group === entry.layer.group) return;
    const group = entry.layer.group;
    if (group) {
      const span = placed.slice(start, index + 1);
      const left = span[0]!.left;
      const right = span[span.length - 1]!.right;
      const top = Math.max(...span.map((item) => item.half));
      b.label(group, [(left + right) / 2, top + 0.75, 0], 'group', null, [left, right]);
    }
    start = index + 1;
  });

  return b.layout;
}

/** Shortens a module path for a label: the last two parts. */
export function shortPath(path: string): string {
  return path.split('.').slice(-2).join('.');
}

/** Shortens a block path to the part from its first numbered level: `stages.0.layers.1`. */
export function blockLabel(path: string): string {
  const segments = path.split('.');
  const first = segments.findIndex((segment) => /^\d+$/.test(segment));
  return first > 0 ? segments.slice(first - 1).join('.') : path;
}

function moduleTone(module: CheckpointModule): Tone {
  switch (module.role) {
    case 'embedding':
      return 'embedding';
    case 'convolution':
      return 'conv';
    case 'recurrent':
      return 'recurrent';
    case 'norm':
      return 'norm';
    case 'other':
      return 'other';
    case 'dense':
      return module.part === 'attention' ? 'attention' : module.part === 'mlp' ? 'mlp' : 'dense';
  }
}

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

/** Width (along x) and height of the shape drawn for a module. */
function glyphSize(module: CheckpointModule): { depth: number; height: number; width: number } {
  const log = (value: number) => Math.log2(Math.max(value, 1));
  switch (module.role) {
    case 'embedding': {
      const side = clamp(0.5 + 0.1 * log(module.inputs), 0.6, 2.4);
      return { depth: 0.2, height: side, width: side };
    }
    case 'convolution': {
      const area = module.kernel.reduce((total, size) => total * size, 1);
      const side = clamp(0.35 + 0.05 * log(module.inputs * area), 0.4, 1.2);
      return {
        depth: clamp(0.08 + 0.05 * log(module.outputs), 0.1, 0.7),
        height: side,
        width: side,
      };
    }
    case 'dense':
      return {
        depth: 0.12,
        height: clamp(0.2 + 0.045 * log(module.outputs), 0.25, 1.1),
        width: clamp(0.2 + 0.045 * log(module.inputs), 0.25, 1.1),
      };
    case 'recurrent':
      return { depth: 0.3, height: 1, width: 1 };
    case 'norm':
      return { depth: 0.1, height: 0.5, width: 0.5 };
    case 'other':
      return { depth: 0.2, height: 0.2, width: 0.2 };
  }
}

function drawModule(b: Builder, module: CheckpointModule, index: number, x: number, y: number) {
  const size = glyphSize(module);
  const tone = moduleTone(module);
  switch (module.role) {
    case 'convolution': {
      const sheets = Math.max(1, Math.min(module.outputs, 6));
      for (let i = 0; i < sheets; i += 1) {
        const at = x + (sheets === 1 ? size.depth / 2 : (i / (sheets - 1)) * size.depth);
        b.sheet([at, y, 0], [SHEET, size.height, size.width], tone, index);
      }
      break;
    }
    case 'recurrent': {
      const radius = size.height / 2;
      const segments = 48;
      for (let i = 0; i < segments; i += 1) {
        const a = (i / segments) * Math.PI * 2;
        const c = ((i + 1) / segments) * Math.PI * 2;
        b.line(
          [x + size.depth / 2, y + Math.cos(a) * radius, Math.sin(a) * radius],
          [x + size.depth / 2, y + Math.cos(c) * radius, Math.sin(c) * radius],
          tone,
          index,
        );
      }
      break;
    }
    case 'norm': {
      const radius = size.height / 2;
      const segments = 40;
      for (let i = 0; i < segments; i += 1) {
        const a = (i / segments) * Math.PI * 2;
        const c = ((i + 1) / segments) * Math.PI * 2;
        b.line(
          [x + size.depth / 2, y + Math.cos(a) * radius, Math.sin(a) * radius],
          [x + size.depth / 2, y + Math.cos(c) * radius, Math.sin(c) * radius],
          tone,
          index,
        );
      }
      break;
    }
    default:
      b.sheet(
        [x + size.depth / 2, y, 0],
        [module.role === 'other' ? size.depth : 0.03, size.height, size.width],
        tone,
        index,
      );
  }
  b.hit([x + size.depth / 2, y, 0], [Math.max(size.depth, 0.2), size.height, size.width], index);
}

/**
 * Lays out a checkpoint read from its tensors. Each repeated block is a column with its
 * modules from top to bottom; modules outside blocks stand on their own.
 */
export function checkpointLayout(network: CheckpointNetwork): NetworkLayout {
  const b = new Builder();
  const columns: { block: string | null; modules: number[] }[] = [];
  network.modules.forEach((module, index) => {
    const last = columns[columns.length - 1];
    if (module.block && last?.block === module.block) last.modules.push(index);
    else columns.push({ block: module.block, modules: [index] });
  });

  const centers = new Array<number>(network.modules.length).fill(0);
  let cursor = 0;
  let lastLabel = Number.NEGATIVE_INFINITY;
  let staggered = false;
  // Neighbors with the same parent are labeled by their last part alone: `layers.0`, `1`, `2`.
  let lastParent: string | null = null;
  const parentOf = (path: string) => path.slice(0, Math.max(0, path.lastIndexOf('.')));
  const lastPart = (path: string) => path.slice(path.lastIndexOf('.') + 1);
  columns.forEach((column, columnIndex) => {
    const sizes = column.modules.map((index) => glyphSize(network.modules[index]!));
    const depth = Math.max(0.3, ...sizes.map((size) => size.depth));
    const gap = 0.22;
    const height = sizes.reduce((sum, size) => sum + size.height, 0) + gap * (sizes.length - 1);
    let top = height / 2;
    column.modules.forEach((index, row) => {
      const size = sizes[row]!;
      const y = top - size.height / 2;
      drawModule(b, network.modules[index]!, index, cursor + (depth - size.depth) / 2, y);
      centers[index] = cursor + depth / 2;
      top -= size.height + gap;
    });
    const center = cursor + depth / 2;
    if (column.block) {
      // A faint frame groups the modules of one block.
      const pad = 0.12;
      const x0 = cursor - pad;
      const x1 = cursor + depth + pad;
      const y0 = -height / 2 - pad;
      const y1 = height / 2 + pad;
      const first = column.modules[0]!;
      const corners: Vec3[] = [
        [x0, y1, 0],
        [x1, y1, 0],
        [x1, y0, 0],
        [x0, y0, 0],
      ];
      corners.forEach((corner, i) => {
        b.line(corner, corners[(i + 1) % 4]!, 'link', first, { faint: true });
      });
      const parent = parentOf(column.block);
      const text = parent === lastParent ? lastPart(column.block) : blockLabel(column.block);
      lastParent = parent;
      staggered = !staggered && center - lastLabel < 1.25 && text.length > 3;
      const above = height / 2 + 0.45 + (staggered ? 0.55 : 0);
      b.label(text, [center, above, 0], 'group', null, [x0, x1]);
    } else {
      const index = column.modules[0]!;
      const path = network.modules[index]!.path;
      const parent = parentOf(path);
      const text = parent && parent === lastParent ? lastPart(path) : shortPath(path);
      lastParent = parent;
      staggered = !staggered && center - lastLabel < 1.25;
      b.label(text, [center, -height / 2 - 0.4 - (staggered ? 0.55 : 0), 0], 'layer', index);
    }
    lastLabel = center;
    const nextColumn = columns[columnIndex + 1];
    const between = column.block && nextColumn?.block ? 0.75 : 1.1;
    cursor += depth + between;
  });
  b.layout.centers.push(...centers);
  return b.layout;
}
