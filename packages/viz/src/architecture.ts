import type { ArchitectureSpec } from '@trainloss/models';
import type { Object3D } from 'three';
import {
  Box3,
  BoxGeometry,
  BufferGeometry,
  Color,
  CylinderGeometry,
  Float32BufferAttribute,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  Line,
  LineDashedMaterial,
  LineSegments,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  AdditiveBlending,
  PlaneGeometry,
  Points,
  Quaternion,
  RingGeometry,
  TorusGeometry,
  Vector3,
  type Intersection,
  type Material,
} from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import {
  ATTENTION_RADIUS,
  BEAM_RADIUS,
  KV_RADIUS,
  PLANE_SIZE,
  towerLayout,
  type HeadSlot,
  type TowerLayout,
} from './layout';
import { growDelay, grown, growth, shrinkage, shrunk } from './grow';
import { beamMaterial, lineMaterial, PALETTE, panelMaterial, pointsMaterial } from './materials';

export type ElementKind =
  | 'embedding'
  | 'positions'
  | 'output'
  | 'final_norm'
  | 'head'
  | 'kv'
  | 'mlp'
  | 'mlp_matrix'
  | 'norm'
  | 'stream';

/** What the pointer is over or what is selected. */
export interface ElementTarget {
  kind: ElementKind;
  layer: number | null;
  /** Head or key/value group index. */
  index: number | null;
  /** MLP matrix name or norm role. */
  part: string | null;
}

export function sameTarget(a: ElementTarget | null, b: ElementTarget | null): boolean {
  if (!a || !b) return a === b;
  return a.kind === b.kind && a.layer === b.layer && a.index === b.index && a.part === b.part;
}

/**
 * A part of the model that can be shown alone, or lit within what is shown: a layer, its
 * attention heads (all of them, one query head with its key/value group, or one kind),
 * one of its norms, its MLP (or one of the MLP's matrices or drawn units), the input
 * tables or the output end.
 */
export type FocusPart =
  | { kind: 'layer'; layer: number }
  | { kind: 'heads'; layer: number; head?: number; only?: 'query' | 'kv' }
  | { kind: 'norm'; layer: number | null; role?: string }
  | { kind: 'mlp'; layer: number; matrix?: 'gate' | 'up' | 'down'; point?: number }
  | { kind: 'embedding' }
  | { kind: 'output' };

/** What a zoomed-in view keeps on screen, and what its current step lights. */
export interface PartFocus {
  keep: FocusPart[];
  lit: FocusPart[];
}

/** How long hidden parts take to fade out, in seconds. */
const FADE_SECONDS = 0.35;

/** Whether an element belongs to a part. `group` is a query head's key/value group. */
export function partHas(
  part: FocusPart,
  target: ElementTarget,
  group: number | null = null,
): boolean {
  switch (part.kind) {
    case 'layer':
      return target.layer === part.layer && target.kind !== 'stream';
    case 'heads': {
      if (target.layer !== part.layer) return false;
      if (target.kind !== 'head' && target.kind !== 'kv') return false;
      if (part.only === 'query' && target.kind !== 'head') return false;
      if (part.only === 'kv' && target.kind !== 'kv') return false;
      if (part.head === undefined) return true;
      return target.kind === 'head' ? target.index === part.head : target.index === group;
    }
    case 'norm':
      if (part.layer === null) return target.kind === 'final_norm';
      return (
        target.kind === 'norm' &&
        target.layer === part.layer &&
        (part.role === undefined || target.part === part.role)
      );
    case 'mlp':
      if (target.layer !== part.layer) return false;
      if (target.kind === 'mlp') return part.matrix === undefined;
      return (
        target.kind === 'mlp_matrix' && (part.matrix === undefined || target.part === part.matrix)
      );
    case 'embedding':
      return target.kind === 'embedding' || target.kind === 'positions';
    case 'output':
      return target.kind === 'output' || target.kind === 'final_norm';
  }
}

/** Whether a ring or link line of a layer belongs to a part. */
function partHasLine(part: FocusPart, layer: number, line: 'attention' | 'mlp'): boolean {
  if (part.kind === 'layer') return part.layer === layer;
  if (part.kind === 'heads') return part.layer === layer && line === 'attention';
  if (part.kind === 'mlp') return part.layer === layer && line === 'mlp';
  return false;
}

export interface ArchitectureOptions {
  spacing?: number;
  pixelRatio?: number;
  /** Called when a layer label is clicked. */
  onLayerLabel?: (layer: number) => void;
}

const UP = new Vector3(0, 1, 0);
const MLP_POINTS_PER_LAYER = { min: 72, max: 520 };

/** MLP points drawn per layer for a feed-forward width; each stands for a run of units. */
export function mlpPointsPerLayer(intermediateSize: number): number {
  return Math.round(
    Math.min(MLP_POINTS_PER_LAYER.max, Math.max(MLP_POINTS_PER_LAYER.min, intermediateSize / 8)),
  );
}

/** An instance that grows from nothing to its place. */
interface GrowingInstance {
  mesh: InstancedMesh;
  index: number;
  position: Vector3;
  quaternion: Quaternion;
  scale: Vector3;
  delay: number;
}

/** What an edit added and how long ago, while it grows in. */
interface Growth {
  elapsed: number;
  lastDelay: number;
  instances: GrowingInstance[];
  points: { index: number; size: number; delay: number }[];
  /** Delay per added layer, for its rings and label. */
  layers: Map<number, number>;
  labels: { element: HTMLElement; delay: number }[];
}
const NORM_TUBE = 0.012;

function circlePoints(radius: number, y: number, segments = 72): Vector3[] {
  const points: Vector3[] = [];
  for (let i = 0; i <= segments; i += 1) {
    const angle = (i / segments) * Math.PI * 2;
    points.push(new Vector3(Math.cos(angle) * radius, y, Math.sin(angle) * radius));
  }
  return points;
}

/**
 * Line segments tagged with a layer, drawn as one object. Focusing a layer scales the
 * vertex colors of the others instead of creating one material per layer.
 */
class LayerLines {
  private readonly positions: number[] = [];
  private readonly colors: number[] = [];
  private readonly layers: number[] = [];
  private readonly parts: ('attention' | 'mlp')[] = [];
  private base: Float32Array = new Float32Array();
  object: LineSegments | null = null;

  segment(a: Vector3, b: Vector3, layer: number, color: Color, part: 'attention' | 'mlp'): void {
    this.positions.push(a.x, a.y, a.z, b.x, b.y, b.z);
    this.colors.push(color.r, color.g, color.b, color.r, color.g, color.b);
    this.layers.push(layer, layer);
    this.parts.push(part, part);
  }

  loop(points: Vector3[], layer: number, color: Color, part: 'attention' | 'mlp'): void {
    for (let i = 0; i < points.length - 1; i += 1)
      this.segment(points[i]!, points[i + 1]!, layer, color, part);
  }

  build(opacity: number, track: <T extends { dispose(): void }>(item: T) => T): LineSegments {
    const geometry = track(new BufferGeometry());
    geometry.setAttribute('position', new Float32BufferAttribute(this.positions, 3));
    this.base = new Float32Array(this.colors);
    geometry.setAttribute('color', new Float32BufferAttribute(this.colors, 3));
    const material = track(lineMaterial(0xffffff, opacity));
    material.vertexColors = true;
    this.object = new LineSegments(geometry, material);
    return this.object;
  }

  setFactors(factor: (layer: number, part: 'attention' | 'mlp') => number): void {
    if (!this.object) return;
    const colors = this.object.geometry.getAttribute('color') as Float32BufferAttribute;
    const array = colors.array as Float32Array;
    for (let vertex = 0; vertex < this.layers.length; vertex += 1) {
      const scale = factor(this.layers[vertex] ?? 0, this.parts[vertex] ?? 'attention');
      for (let channel = 0; channel < 3; channel += 1) {
        array[vertex * 3 + channel] = (this.base[vertex * 3 + channel] ?? 0) * scale;
      }
    }
    colors.needsUpdate = true;
  }
}

/**
 * A note over the residual stream, such as the token the model would predict from there.
 * It is written at `from` and a line carries it on to `to` while it stays the same. A
 * state is a point of the stream: 0 is the input to the first layer, n the output of layer n.
 */
export interface LayerNote {
  from: number;
  to: number;
  text: string;
}

/** The color of notes over the stream and the lines that carry them on. */
const NOTE_COLOR = 0xffe2b8;
/** How far the first row of notes sits above the outside of the layers, and the second above it. */
const NOTE_LIFT = 0.35;
const NOTE_ROW = 0.45;
/** Room for a row of notes' own height, so what is written above them clears them. */
const NOTE_HEIGHT = 0.85;
/** About half the height of a note's text, in scene units at a usual zoom. */
const NOTE_LABEL_HALF_HEIGHT = 0.2;

function label(text: string, className: string): CSS2DObject {
  const element = document.createElement('div');
  element.className = className;
  element.textContent = text;
  return new CSS2DObject(element);
}

/**
 * Builds the architecture as one group of instanced meshes, so a 32-layer model costs
 * about a dozen draw calls. The stream runs along +x in world space.
 */
export class ArchitectureModel {
  readonly group = new Group();
  readonly layout: TowerLayout;
  readonly spec: ArchitectureSpec;

  private readonly pickables: Object3D[] = [];
  private readonly disposables: { dispose(): void }[] = [];
  private headMesh!: InstancedMesh;
  private headSlots: { layer: number; slot: HeadSlot }[] = [];
  private neuronPoints!: Points;
  private neuronLayers!: Uint16Array;
  private matrixMeshes: { mesh: InstancedMesh; part: 'gate' | 'up' | 'down'; base: Color }[] = [];
  private normMesh!: InstancedMesh;
  private normSlots: { layer: number | null; role: string; base: Color }[] = [];
  private planes: { mesh: InstancedMesh; kind: ElementKind }[] = [];
  private headBaseColors: Color[] = [];
  private readonly ringLines = new LayerLines();
  private neuronsPerLayerCount = 0;
  private baseNeuronColors = new Float32Array();
  private readonly neuronValues = new Map<number, Float32Array>();
  private readonly headValues = new Map<number, { query: Float64Array; kv: Float64Array }>();
  /** Query head values from 0 to 1 per layer; set instead of weight norms during a trace. */
  private headLevels: Map<number, Float32Array> | null = null;
  private layerLevels: Float32Array | null = null;
  private focusLayer: number | null = null;
  /** Where a pass is: -1 for the embeddings, a layer, or the layer count for the output. */
  private progress: number | null = null;
  private notes: CSS2DObject[] = [];
  /** The lines that carry a note on over the layers where it stays the same. */
  private noteLines: Line[] = [];
  private readonly linkLines = new LayerLines();
  private readonly tower = new Group();
  /** The embedding planes and their labels, shown alone by `showInputOnly`. */
  private readonly inputObjects = new Set<Object3D>();
  private readonly layerTags = new Map<number, HTMLElement>();
  private growing: Growth | null = null;
  /** Parts an edit removed, shrinking away before the model is disposed. */
  private leaving: Growth | null = null;
  /** The grid of points drawn on each table plane. */
  private readonly planePoints: { points: Points; kind: ElementKind }[] = [];
  /** Names written beside the tables, and the rail that joins tied ones. */
  private readonly sideLabels: { element: HTMLElement; kind: ElementKind }[] = [];
  private tiedRail: Line | null = null;
  /** A part shown alone, and how far what is outside it has faded, from 0 to 1. */
  private focus: PartFocus | null = null;
  private fade = 1;
  private emphasisArgs: {
    hover: ElementTarget | null;
    selected: ElementTarget | null;
    focusLayer: number | null;
    progress: number | null;
  } = { hover: null, selected: null, focusLayer: null, progress: null };

  constructor(spec: ArchitectureSpec, options: ArchitectureOptions = {}) {
    this.spec = spec;
    this.layout = towerLayout(spec, options.spacing ? { spacing: options.spacing } : {});
    // Build bottom-to-top along +y, then turn the whole model so the stream runs along +x.
    const tower = this.tower;
    tower.rotation.z = -Math.PI / 2;
    this.group.add(tower);

    this.buildStream(tower);
    this.buildHeads(tower);
    this.buildMlp(tower, options.pixelRatio ?? 1);
    this.buildNorms(tower);
    this.buildPlanes(tower);
    this.buildLabels(tower, options.onLayerLabel);
  }

  private track<T extends { dispose(): void }>(item: T): T {
    this.disposables.push(item);
    return item;
  }

  private buildStream(tower: Group): void {
    const { layout } = this;
    const bottom = layout.embedding.y;
    const top = layout.output.y;
    const geometry = this.track(
      new CylinderGeometry(BEAM_RADIUS, BEAM_RADIUS, top - bottom, 24, 1, true),
    );
    const beam = new Mesh(geometry, this.track(beamMaterial(PALETTE.stream, 0.3)));
    beam.position.y = (top + bottom) / 2;
    beam.userData['target'] = { kind: 'stream', layer: null, index: null, part: null };
    tower.add(beam);
    this.pickables.push(beam);

    if (layout.rotaryFraction > 0 && layout.blocks.length) {
      const start = layout.blocks[0]!.y;
      const end = layout.blocks[layout.blocks.length - 1]!.y + 0.7;
      const turns = (end - start) * 2;
      const points: Vector3[] = [];
      const steps = Math.ceil(turns * 40);
      for (let i = 0; i <= steps; i += 1) {
        const t = i / steps;
        const angle = t * turns * Math.PI * 2;
        points.push(
          new Vector3(Math.cos(angle) * 0.17, start + t * (end - start), Math.sin(angle) * 0.17),
        );
      }
      const helix = new Line(
        this.track(new BufferGeometry().setFromPoints(points)),
        this.track(lineMaterial(PALETTE.query, 0.12 + 0.25 * layout.rotaryFraction)),
      );
      tower.add(helix);
    }
  }

  private buildHeads(tower: Group): void {
    const slots = this.layout.blocks.flatMap((block) =>
      block.attention.heads.map((slot) => ({ layer: block.layer, slot, y: block.attention.y })),
    );
    this.headSlots = slots.map(({ layer, slot }) => ({ layer, slot }));
    const geometry = this.track(new BoxGeometry(1, 1, 1));
    geometry.setAttribute(
      'emphasis',
      new InstancedBufferAttribute(new Float32Array(slots.length), 1),
    );
    const mesh = new InstancedMesh(geometry, this.track(panelMaterial(0.95)), slots.length);
    const matrix = new Matrix4();
    const rotation = new Quaternion();
    const position = new Vector3();
    const scale = new Vector3();

    slots.forEach(({ slot, y }, index) => {
      const radius = slot.kind === 'kv' ? KV_RADIUS : ATTENTION_RADIUS;
      const chord = 2 * radius * Math.sin(Math.min(slot.span, Math.PI) / 2);
      const height = slot.window === null ? 0.2 : 0.11;
      position.set(Math.cos(slot.angle) * radius, y, Math.sin(slot.angle) * radius);
      rotation.setFromAxisAngle(UP, -(slot.angle + Math.PI / 2));
      scale.set(chord * (slot.kind === 'kv' ? 0.86 : 0.74), height, 0.022);
      mesh.setMatrixAt(index, matrix.compose(position, rotation, scale));
      const color = (slot.kind === 'kv' ? PALETTE.kv : PALETTE.query).clone();
      this.headBaseColors.push(color);
      mesh.setColorAt(index, color);
    });

    // Link each shared key/value plate to the query heads that read it.
    for (const { layer, slot, y } of slots) {
      if (slot.kind !== 'kv') continue;
      for (const member of slots) {
        if (
          member.slot.kind !== 'query' ||
          member.layer !== layer ||
          member.slot.group !== slot.group
        ) {
          continue;
        }
        this.linkLines.segment(
          new Vector3(Math.cos(slot.angle) * KV_RADIUS, y, Math.sin(slot.angle) * KV_RADIUS),
          new Vector3(
            Math.cos(member.slot.angle) * (ATTENTION_RADIUS - 0.02),
            y,
            Math.sin(member.slot.angle) * (ATTENTION_RADIUS - 0.02),
          ),
          layer,
          PALETTE.kv,
          'attention',
        );
      }
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.userData['pick'] = 'heads';
    tower.add(mesh);
    this.headMesh = mesh;
    this.pickables.push(mesh);

    if (slots.some(({ slot }) => slot.kind === 'kv'))
      tower.add(this.linkLines.build(0.16, this.track.bind(this)));
  }

  private buildMlp(tower: Group, pixelRatio: number): void {
    const { blocks } = this.layout;
    const perLayer = mlpPointsPerLayer(this.spec.intermediateSize);
    const count = perLayer * blocks.length;
    this.neuronsPerLayerCount = perLayer;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const sizes = new Float32Array(count);
    this.neuronLayers = new Uint16Array(count);
    let point = 0;
    for (const block of blocks) {
      const { innerRadius, outerRadius, y } = block.mlp;
      for (let i = 0; i < perLayer; i += 1) {
        const angle = (i / perLayer) * Math.PI * 2;
        // Spread points across the band with a low-discrepancy sequence.
        const band = (i * 0.618034) % 1;
        const radius = innerRadius + 0.08 + band * (outerRadius - innerRadius - 0.16);
        positions.set([Math.cos(angle) * radius, y, Math.sin(angle) * radius], point * 3);
        colors.set([PALETTE.mlp.r, PALETTE.mlp.g, PALETTE.mlp.b], point * 3);
        sizes[point] = 0.04;
        this.neuronLayers[point] = block.layer;
        point += 1;
      }
    }
    const geometry = this.track(new BufferGeometry());
    geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
    this.baseNeuronColors = colors.slice();
    geometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
    geometry.setAttribute('size', new Float32BufferAttribute(sizes, 1));
    geometry.setAttribute('emphasis', new Float32BufferAttribute(new Float32Array(count), 1));
    this.neuronPoints = new Points(geometry, this.track(pointsMaterial(pixelRatio, 0.7)));
    this.neuronPoints.userData['pick'] = 'neurons';
    tower.add(this.neuronPoints);
    this.pickables.push(this.neuronPoints);

    // Translucent discs for the matrices that feed and drain the MLP units.
    const offsets = { gate: -0.08, up: -0.04, down: 0.05 };
    const tints = { gate: new Color(0xff8f6b), up: PALETTE.mlp, down: new Color(0xffd08a) };
    const parts = blocks[0]?.mlp.matrices ?? [];
    for (const part of parts) {
      const block0 = blocks[0]!;
      const geometryRing = this.track(
        new RingGeometry(block0.mlp.innerRadius, block0.mlp.outerRadius, 72, 1),
      );
      geometryRing.rotateX(-Math.PI / 2);
      const material = this.track(
        new MeshBasicMaterial({
          transparent: true,
          opacity: 0.022,
          depthWrite: false,
          fog: false,
          blending: AdditiveBlending,
          side: 2,
        }),
      );
      const mesh = new InstancedMesh(geometryRing, material, blocks.length);
      const matrix = new Matrix4();
      blocks.forEach((block, index) => {
        mesh.setMatrixAt(index, matrix.makeTranslation(0, block.mlp.y + offsets[part], 0));
        mesh.setColorAt(index, tints[part]);
        this.ringLines.loop(
          circlePoints(block.mlp.outerRadius, block.mlp.y + offsets[part]),
          block.layer,
          PALETTE.mlp,
          'mlp',
        );
      });
      mesh.userData['pick'] = 'matrix';
      mesh.userData['part'] = part;
      // The discs are faint and wide; picking them would hide the heads behind them.
      tower.add(mesh);
      this.matrixMeshes.push({ mesh, part, base: tints[part].clone() });
    }
    for (const block of blocks) {
      this.ringLines.loop(
        circlePoints(block.mlp.innerRadius, block.mlp.y),
        block.layer,
        PALETTE.mlp,
        'mlp',
      );
      this.ringLines.loop(
        circlePoints(ATTENTION_RADIUS + 0.04, block.attention.y, 96),
        block.layer,
        PALETTE.query,
        'attention',
      );
    }
    tower.add(this.ringLines.build(0.09, this.track.bind(this)));
  }

  private buildNorms(tower: Group): void {
    const slots: { y: number; radius: number; layer: number | null; role: string }[] = [];
    for (const block of this.layout.blocks) {
      for (const norm of block.norms) slots.push({ ...norm, layer: block.layer });
    }
    if (this.layout.finalNorm) {
      slots.push({ y: this.layout.finalNorm.y, radius: 0.22, layer: null, role: 'final' });
    }
    const geometry = this.track(new TorusGeometry(1, NORM_TUBE, 6, 64));
    geometry.rotateX(Math.PI / 2);
    const material = this.track(
      new MeshBasicMaterial({
        transparent: true,
        opacity: 0.35,
        depthWrite: false,
        fog: false,
        blending: AdditiveBlending,
      }),
    );
    const mesh = new InstancedMesh(geometry, material, Math.max(1, slots.length));
    mesh.count = slots.length;
    const matrix = new Matrix4();
    slots.forEach((slot, index) => {
      matrix.makeScale(slot.radius, 1, slot.radius).setPosition(0, slot.y, 0);
      mesh.setMatrixAt(index, matrix);
      mesh.setColorAt(index, PALETTE.norm);
      this.normSlots.push({ layer: slot.layer, role: slot.role, base: PALETTE.norm.clone() });
    });
    mesh.userData['pick'] = 'norms';
    tower.add(mesh);
    this.normMesh = mesh;
    this.pickables.push(mesh);
  }

  private plane(
    tower: Group,
    kind: ElementKind,
    y: number,
    size: number,
    color: Color,
    opacity: number,
  ) {
    const geometry = this.track(new PlaneGeometry(1, 1));
    geometry.rotateX(-Math.PI / 2);
    geometry.setAttribute('emphasis', new InstancedBufferAttribute(new Float32Array(1), 1));
    const mesh = new InstancedMesh(geometry, this.track(panelMaterial(opacity)), 1);
    mesh.setMatrixAt(0, new Matrix4().makeScale(size, 1, size).setPosition(0, y, 0));
    mesh.setColorAt(0, color);
    mesh.userData['pick'] = 'plane';
    mesh.userData['kind'] = kind;
    tower.add(mesh);
    this.pickables.push(mesh);
    this.planes.push({ mesh, kind });

    // A grid of points across the plane stands for rows of the table.
    const grid = 28;
    const positions: number[] = [];
    for (let i = 0; i < grid; i += 1) {
      for (let j = 0; j < grid; j += 1) {
        positions.push(((i + 0.5) / grid - 0.5) * size, y, ((j + 0.5) / grid - 0.5) * size);
      }
    }
    const count = grid * grid;
    const pointGeometry = this.track(new BufferGeometry());
    pointGeometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
    const colors = new Float32Array(count * 3);
    for (let i = 0; i < count; i += 1) colors.set([color.r, color.g, color.b], i * 3);
    pointGeometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
    pointGeometry.setAttribute(
      'size',
      new Float32BufferAttribute(new Float32Array(count).fill(0.03), 1),
    );
    pointGeometry.setAttribute('emphasis', new Float32BufferAttribute(new Float32Array(count), 1));
    const points = new Points(pointGeometry, this.track(pointsMaterial(1, opacity * 0.7)));
    tower.add(points);
    this.planePoints.push({ points, kind });
    if (kind === 'embedding' || kind === 'positions') {
      this.inputObjects.add(mesh);
      this.inputObjects.add(points);
    }
  }

  private buildPlanes(tower: Group): void {
    const { layout } = this;
    this.plane(tower, 'embedding', layout.embedding.y, PLANE_SIZE, PALETTE.embedding, 1);
    if (layout.positions) {
      this.plane(tower, 'positions', layout.positions.y, PLANE_SIZE * 0.62, PALETTE.query, 0.8);
    }
    const outputSize = layout.output.kind === 'pooler' ? 1.2 : PLANE_SIZE;
    this.plane(
      tower,
      'output',
      layout.output.y,
      outputSize,
      PALETTE.embedding,
      layout.output.tied ? 0.45 : 1,
    );

    if (layout.output.tied) {
      // A dashed rail outside the model joins the two ends that share one matrix.
      const edge = PLANE_SIZE / 2 + 0.35;
      const points = [
        new Vector3(edge - 0.35, layout.embedding.y, 0),
        new Vector3(edge, layout.embedding.y, 0),
        new Vector3(edge, layout.output.y, 0),
        new Vector3(edge - 0.35, layout.output.y, 0),
      ];
      const geometry = this.track(new BufferGeometry().setFromPoints(points));
      const material = this.track(
        new LineDashedMaterial({
          color: PALETTE.embedding,
          dashSize: 0.18,
          gapSize: 0.12,
          transparent: true,
          opacity: 0.45,
          depthWrite: false,
          fog: false,
          blending: AdditiveBlending,
        }),
      );
      const rail = new Line(geometry, material);
      rail.computeLineDistances();
      tower.add(rail);
      this.tiedRail = rail;
    }
  }

  private buildLabels(tower: Group, onLayerLabel?: (layer: number) => void): void {
    const { layout } = this;
    const add = (object: CSS2DObject, position: Vector3) => {
      object.position.copy(position);
      tower.add(object);
    };
    // Local +x points down once the tower is turned on its side.
    const below = PLANE_SIZE / 2 + 0.45;
    const tokenLabel = label('Token embedding', 'trainloss-viz-label');
    add(tokenLabel, new Vector3(below, layout.embedding.y, 0));
    this.inputObjects.add(tokenLabel);
    this.sideLabels.push({ element: tokenLabel.element, kind: 'embedding' });
    if (layout.positions) {
      const positionLabel = label('Position embedding', 'trainloss-viz-label');
      add(positionLabel, new Vector3(below * 0.62 + 0.3, layout.positions.y - 0.25, 0));
      this.inputObjects.add(positionLabel);
      this.sideLabels.push({ element: positionLabel.element, kind: 'positions' });
    }
    const outputLabel = label(
      layout.output.kind === 'pooler' ? 'Pooler' : 'LM head',
      'trainloss-viz-label',
    );
    add(
      outputLabel,
      new Vector3(layout.output.kind === 'pooler' ? 1.1 : below, layout.output.y, 0),
    );
    this.sideLabels.push({ element: outputLabel.element, kind: 'output' });

    const step = layout.blocks.length > 36 ? 2 : 1;
    const radius = (layout.blocks[0]?.mlp.outerRadius ?? 2) + 0.35;
    for (const block of layout.blocks) {
      if (block.layer % step !== 0) continue;
      // Labels count from 1, like the rest of the app; data-layer keeps the index.
      const tag = label(String(block.layer + 1), 'trainloss-viz-layer');
      tag.element.dataset['layer'] = String(block.layer);
      this.layerTags.set(block.layer, tag.element);
      if (onLayerLabel) {
        tag.element.style.pointerEvents = 'auto';
        tag.element.addEventListener('click', () => onLayerLabel(block.layer));
      }
      add(tag, new Vector3(radius, block.y + 0.35, 0));
    }
  }

  /** Hides every layer, leaving the embedding tables that tokens are looked up in. */
  showInputOnly(on: boolean): void {
    for (const child of this.tower.children) {
      child.visible = !on || this.inputObjects.has(child);
    }
  }

  /** Objects the pointer can hit. */
  get targets(): Object3D[] {
    return this.pickables;
  }

  targetFor(hit: Intersection): ElementTarget | null {
    const object = hit.object;
    const pick = object.userData['pick'] as string | undefined;
    const direct = object.userData['target'] as ElementTarget | undefined;
    if (direct) return direct;
    if (pick === 'heads' && hit.instanceId !== undefined) {
      const entry = this.headSlots[hit.instanceId];
      if (!entry) return null;
      return {
        kind: entry.slot.kind === 'kv' ? 'kv' : 'head',
        layer: entry.layer,
        index: entry.slot.index,
        part: null,
      };
    }
    if (pick === 'neurons' && hit.index !== undefined) {
      return { kind: 'mlp', layer: this.neuronLayers[hit.index] ?? 0, index: null, part: null };
    }
    if (pick === 'matrix' && hit.instanceId !== undefined) {
      return {
        kind: 'mlp_matrix',
        layer: hit.instanceId,
        index: null,
        part: object.userData['part'] as string,
      };
    }
    if (pick === 'norms' && hit.instanceId !== undefined) {
      const slot = this.normSlots[hit.instanceId];
      if (!slot) return null;
      return slot.layer === null
        ? { kind: 'final_norm', layer: null, index: null, part: null }
        : { kind: 'norm', layer: slot.layer, index: null, part: slot.role };
    }
    if (pick === 'plane') {
      return { kind: object.userData['kind'] as ElementKind, layer: null, index: null, part: null };
    }
    return null;
  }

  /**
   * Where the camera should look to show one stage of a pass: -1 or below for the
   * embeddings, a layer, or the layer count and above for the output.
   */
  stageCenter(stage: number): Vector3 {
    const { layout } = this;
    const along =
      stage < 0
        ? layout.embedding.y
        : stage >= this.spec.layers
          ? layout.output.y
          : (layout.blocks[stage]?.y ?? 0) + 0.5;
    return new Vector3(along, 0, 0).applyMatrix4(this.group.matrixWorld);
  }

  /** A box around the whole model and the notes over it, in world space. */
  bounds(): Box3 {
    this.group.updateMatrixWorld(true);
    return this.withNotes(new Box3().setFromObject(this.group));
  }

  /** Raises the top of a box to the notes written over the stream, which have no shape. */
  private withNotes(box: Box3): Box3 {
    const point = new Vector3();
    for (const note of this.notes) {
      note.getWorldPosition(point);
      box.max.y = Math.max(box.max.y, point.y + NOTE_LABEL_HALF_HEIGHT);
    }
    return box;
  }

  /**
   * A box around a few stages of a pass, from `from` to `to`, wide enough for the rings:
   * what the camera frames to follow a pass with the stages on either side in view.
   */
  stagesBox(from: number, to: number): Box3 {
    const radius = (this.layout.blocks[0]?.mlp.outerRadius ?? 2) + 0.4;
    const start = this.stageCenter(from);
    const end = this.stageCenter(to);
    const box = new Box3().setFromPoints([start, end]);
    box.min.y -= radius;
    box.max.y += radius;
    box.min.z -= radius;
    box.max.z += radius;
    return this.withNotes(box);
  }

  /**
   * A point above a stage of a pass, where notes about that stage are written: clear of
   * the stage and of the rows of notes over the stream.
   */
  stageTop(stage: number): Vector3 {
    const { layout } = this;
    const radius =
      stage >= 0 && stage < this.spec.layers
        ? (layout.blocks[stage]?.mlp.outerRadius ?? 2)
        : stage >= this.spec.layers && layout.output.kind === 'pooler'
          ? 0.6
          : PLANE_SIZE / 2;
    const notes = (layout.blocks[0]?.mlp.outerRadius ?? 2) + NOTE_LIFT + NOTE_ROW + NOTE_HEIGHT;
    return this.stageCenter(stage).add(new Vector3(0, Math.max(radius + 0.3, notes), 0));
  }

  /** Where the camera should look to show one layer. */
  layerCenter(layer: number): Vector3 {
    const block = this.layout.blocks[layer];
    const along = block ? block.y + 0.5 : 0;
    return new Vector3(along, 0, 0).applyMatrix4(this.group.matrixWorld);
  }

  /** A box around parts of the model, in world space: what the camera frames to zoom in. */
  focusBox(parts: FocusPart[]): Box3 {
    const { layout } = this;
    const local = new Box3();
    const ring = (y0: number, y1: number, radius: number) => {
      local.expandByPoint(new Vector3(-radius, y0, -radius));
      local.expandByPoint(new Vector3(radius, y1, radius));
    };
    for (const part of parts) {
      if (part.kind === 'embedding') {
        const y = layout.positions
          ? Math.min(layout.embedding.y, layout.positions.y)
          : layout.embedding.y;
        ring(y - 0.2, layout.embedding.y + 0.2, PLANE_SIZE / 2);
        continue;
      }
      if (part.kind === 'output' || (part.kind === 'norm' && part.layer === null)) {
        const top = layout.output.y + 0.2;
        const bottom = (layout.finalNorm?.y ?? layout.output.y) - 0.2;
        ring(bottom, top, part.kind === 'output' ? PLANE_SIZE / 2 : 0.5);
        continue;
      }
      if (part.layer === null) continue;
      const block = layout.blocks[part.layer];
      if (!block) continue;
      if (part.kind === 'layer') {
        const ys = [block.attention.y, block.mlp.y, ...block.norms.map((norm) => norm.y)];
        ring(Math.min(...ys) - 0.25, Math.max(...ys) + 0.25, block.mlp.outerRadius + 0.1);
      } else if (part.kind === 'heads') {
        const y = block.attention.y;
        if (part.head === undefined) {
          ring(y - 0.25, y + 0.25, ATTENTION_RADIUS + 0.15);
        } else {
          const group = this.groupOf(part.layer, part.head);
          for (const { layer, slot } of this.headSlots) {
            if (layer !== part.layer) continue;
            const mine =
              (slot.kind === 'query' && slot.index === part.head) ||
              (slot.kind === 'kv' && slot.index === group);
            if (!mine) continue;
            const radius = slot.kind === 'kv' ? KV_RADIUS : ATTENTION_RADIUS;
            const x = Math.cos(slot.angle) * radius;
            const z = Math.sin(slot.angle) * radius;
            local.expandByPoint(new Vector3(x - 0.3, y - 0.25, z - 0.3));
            local.expandByPoint(new Vector3(x + 0.3, y + 0.25, z + 0.3));
          }
        }
      } else if (part.kind === 'norm') {
        const norm = block.norms.find(
          (entry) => part.role === undefined || entry.role === part.role,
        );
        if (norm) ring(norm.y - 0.15, norm.y + 0.15, norm.radius + 0.15);
      } else {
        ring(block.mlp.y - 0.2, block.mlp.y + 0.2, block.mlp.outerRadius + 0.1);
      }
    }
    this.group.updateMatrixWorld(true);
    const world = new Box3();
    if (local.isEmpty()) return world;
    for (const x of [local.min.x, local.max.x])
      for (const y of [local.min.y, local.max.y])
        for (const z of [local.min.z, local.max.z])
          world.expandByPoint(new Vector3(x, y, z).applyMatrix4(this.tower.matrixWorld));
    return world;
  }

  /** The point above parts of the model, where a note about them is written. */
  focusTop(parts: FocusPart[]): Vector3 {
    const box = this.focusBox(parts);
    if (box.isEmpty()) return this.stageTop(0);
    const center = box.getCenter(new Vector3());
    return new Vector3(center.x, box.max.y + 0.15, center.z);
  }

  /** Which drawn MLP unit of its layer a hit is, if it hit one. */
  pointFor(hit: Intersection): number | null {
    if (hit.object.userData['pick'] !== 'neurons' || hit.index === undefined) return null;
    const layer = this.neuronLayers[hit.index] ?? 0;
    return hit.index - layer * this.neuronsPerLayerCount;
  }

  /** The stage of a pass an element belongs to; null for the stream, which runs through all. */
  private stageOf(kind: ElementKind, layer: number | null): number | null {
    if (layer !== null) return layer;
    if (kind === 'embedding' || kind === 'positions') return -1;
    if (kind === 'output' || kind === 'final_norm') return this.spec.layers;
    return null;
  }

  /**
   * Brightens the hovered and selected elements. With a focused layer, everything outside
   * it fades. With a pass in progress, the stage it is at lights up and the stages it has
   * not reached fade: -1 is the embeddings, then each layer, then the output at the layer
   * count.
   */
  setEmphasis(
    hover: ElementTarget | null,
    selected: ElementTarget | null,
    focusLayer: number | null,
    progress: number | null = null,
  ): void {
    this.emphasisArgs = { hover, selected, focusLayer, progress };
    this.applyEmphasis();
  }

  /**
   * Shows one part of the model alone: everything outside `focus.keep` fades away, and
   * `focus.lit` lights up like the stage of a pass. Null shows the whole model again.
   */
  setFocus(focus: PartFocus | null): void {
    const before = this.focus;
    this.focus = focus;
    const sameKeep =
      before !== null &&
      focus !== null &&
      JSON.stringify(before.keep) === JSON.stringify(focus.keep);
    if (focus && !sameKeep) this.fade = 0;
    if (!focus) this.fade = 1;
    this.applyEmphasis();
  }

  /** Whether a part is shown alone. */
  get focused(): boolean {
    return this.focus !== null;
  }

  private groupOf(layer: number | null, head: number | null): number | null {
    if (layer === null || head === null) return null;
    const entry = this.headSlots.find(
      (item) => item.layer === layer && item.slot.kind === 'query' && item.slot.index === head,
    );
    return entry?.slot.group ?? null;
  }

  private applyEmphasis(): void {
    const { hover, selected, focusLayer, progress } = this.emphasisArgs;
    const focus = this.focus;
    const hidden = -2 - this.fade;
    const kept = (target: ElementTarget) =>
      !focus ||
      focus.keep.some((part) =>
        partHas(
          part,
          target,
          part.kind === 'heads' && part.head !== undefined
            ? this.groupOf(part.layer, part.head)
            : null,
        ),
      );
    const lit = (target: ElementTarget) =>
      focus !== null &&
      focus.lit.some((part) =>
        partHas(
          part,
          target,
          part.kind === 'heads' && part.head !== undefined
            ? this.groupOf(part.layer, part.head)
            : null,
        ),
      );
    const level = (target: ElementTarget, layer: number | null) => {
      if (focus) {
        if (!kept(target)) return hidden;
        if (selected && sameTarget(target, selected)) return 2;
        if (hover && sameTarget(target, hover)) return 1;
        return lit(target) ? 2 : 0;
      }
      if (selected && sameTarget(target, selected)) return 2;
      if (hover && sameTarget(target, hover)) return 1;
      // Selecting a whole sublayer lights all of its parts.
      if (selected && selected.layer === layer && layer !== null) {
        if (selected.kind === 'mlp' && (target.kind === 'mlp' || target.kind === 'mlp_matrix'))
          return 2;
      }
      if (progress !== null) {
        const stage = this.stageOf(target.kind, layer);
        if (stage === null) return 0;
        if (stage === progress) return 2;
        return stage > progress ? -1 : 0;
      }
      if (focusLayer !== null && layer !== focusLayer) return -1;
      return 0;
    };

    const headEmphasis = this.headMesh.geometry.getAttribute(
      'emphasis',
    ) as InstancedBufferAttribute;
    this.headSlots.forEach(({ layer, slot }, index) => {
      const target: ElementTarget = {
        kind: slot.kind === 'kv' ? 'kv' : 'head',
        layer,
        index: slot.index,
        part: null,
      };
      let value = level(target, layer);
      // A selected key/value group lights its query heads too.
      if (
        value < 1 &&
        selected?.kind === 'kv' &&
        selected.layer === layer &&
        slot.group === selected.index
      ) {
        value = 1;
      }
      headEmphasis.setX(index, value);
    });
    headEmphasis.needsUpdate = true;

    const pointEmphasis = this.neuronPoints.geometry.getAttribute(
      'emphasis',
    ) as Float32BufferAttribute;
    // A focus on one drawn unit lights that point alone.
    const unit = focus?.lit.find(
      (part): part is Extract<FocusPart, { kind: 'mlp' }> =>
        part.kind === 'mlp' && part.point !== undefined,
    );
    const perLayer = this.neuronsPerLayerCount;
    for (let i = 0; i < this.neuronLayers.length; i += 1) {
      const layer = this.neuronLayers[i] ?? 0;
      let value = level({ kind: 'mlp', layer, index: null, part: null }, layer);
      if (unit && unit.layer === layer && value > hidden)
        value = i - layer * perLayer === unit.point ? 2 : -1;
      pointEmphasis.setX(i, value);
    }
    pointEmphasis.needsUpdate = true;

    const scaled = new Color();
    const factor = (value: number) =>
      value === 2
        ? 2.6
        : value === 1
          ? 1.8
          : value < -1.5
            ? 0.18 * Math.min(1, Math.max(0, value + 3))
            : value === -1
              ? 0.18
              : 1;
    for (const { mesh, part, base } of this.matrixMeshes) {
      for (let layer = 0; layer < mesh.count; layer += 1) {
        const value = level({ kind: 'mlp_matrix', layer, index: null, part }, layer);
        mesh.setColorAt(layer, scaled.copy(base).multiplyScalar(factor(value)));
      }
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
    this.normSlots.forEach((slot, index) => {
      const target: ElementTarget =
        slot.layer === null
          ? { kind: 'final_norm', layer: null, index: null, part: null }
          : { kind: 'norm', layer: slot.layer, index: null, part: slot.role };
      const value = level(target, slot.layer);
      this.normMesh.setColorAt(index, scaled.copy(slot.base).multiplyScalar(factor(value)));
    });
    if (this.normMesh.instanceColor) this.normMesh.instanceColor.needsUpdate = true;

    this.focusLayer = focusLayer;
    this.progress = progress;
    this.applyLineFactors();

    for (const { mesh, kind } of this.planes) {
      const emphasis = mesh.geometry.getAttribute('emphasis') as InstancedBufferAttribute;
      emphasis.setX(0, level({ kind, layer: null, index: null, part: null }, null));
      emphasis.needsUpdate = true;
    }
    for (const { points, kind } of this.planePoints) {
      const emphasis = points.geometry.getAttribute('emphasis') as Float32BufferAttribute;
      const shown = kept({ kind, layer: null, index: null, part: null });
      (emphasis.array as Float32Array).fill(shown ? 0 : hidden);
      emphasis.needsUpdate = true;
    }

    // Names and notes outside the part go with it.
    const visible = (shown: boolean) => (shown ? '' : '0');
    for (const [layer, element] of this.layerTags) {
      element.style.opacity = visible(
        !focus || focus.keep.some((part) => 'layer' in part && part.layer === layer),
      );
    }
    for (const { element, kind } of this.sideLabels) {
      element.style.opacity = visible(kept({ kind, layer: null, index: null, part: null }));
    }
    for (const note of this.notes) note.visible = !focus;
    for (const line of this.noteLines) line.visible = !focus;
    if (this.tiedRail) this.tiedRail.visible = !focus;
  }

  /**
   * Grows in what this model has and `previous` did not: layers past its last one, heads
   * past its head count and MLP units past its width. Call `update` every frame until it
   * returns false. Everything else is in place at once.
   */
  growFrom(previous: ArchitectureSpec): void {
    const newLayer = (layer: number) => layer >= previous.layers;
    const delayOf = (layer: number) => (newLayer(layer) ? growDelay(layer - previous.layers) : 0);
    const instances: GrowingInstance[] = [];
    const matrix = new Matrix4();
    const grow = (mesh: InstancedMesh, index: number, delay: number) => {
      mesh.getMatrixAt(index, matrix);
      const position = new Vector3();
      const quaternion = new Quaternion();
      const scale = new Vector3();
      matrix.decompose(position, quaternion, scale);
      instances.push({ mesh, index, position, quaternion, scale, delay });
    };
    this.headSlots.forEach(({ layer, slot }, index) => {
      const added =
        newLayer(layer) ||
        (slot.kind === 'kv' ? slot.index >= previous.kvHeads : slot.index >= previous.heads);
      if (added) grow(this.headMesh, index, delayOf(layer));
    });
    this.normSlots.forEach((slot, index) => {
      if (slot.layer !== null && newLayer(slot.layer))
        grow(this.normMesh, index, delayOf(slot.layer));
    });
    for (const { mesh } of this.matrixMeshes) {
      for (let layer = 0; layer < mesh.count; layer += 1)
        if (newLayer(layer)) grow(mesh, layer, delayOf(layer));
    }
    const before = mlpPointsPerLayer(previous.intermediateSize);
    const perLayer = this.neuronsPerLayerCount;
    const sizes = this.neuronPoints.geometry.getAttribute('size') as Float32BufferAttribute;
    const points: Growth['points'] = [];
    for (let point = 0; point < this.neuronLayers.length; point += 1) {
      const layer = this.neuronLayers[point] ?? 0;
      if (newLayer(layer) || point - layer * perLayer >= before)
        points.push({ index: point, size: sizes.getX(point), delay: delayOf(layer) });
    }
    const layers = new Map<number, number>();
    const labels: Growth['labels'] = [];
    for (let layer = previous.layers; layer < this.spec.layers; layer += 1) {
      layers.set(layer, delayOf(layer));
      const tag = this.layerTags.get(layer);
      if (tag) labels.push({ element: tag, delay: delayOf(layer) });
    }
    if (!instances.length && !points.length && !layers.size) return;
    const lastDelay = Math.max(
      0,
      ...instances.map((item) => item.delay),
      ...points.map((item) => item.delay),
    );
    this.growing = { elapsed: 0, lastDelay, instances, points, layers, labels };
    this.update(0);
  }

  /**
   * Shrinks away what this model has and `next` does not, the reverse of `growFrom`:
   * layers past its last one, heads past its head count and MLP units past its width.
   * Everything else is hidden at once, since the model built for `next` draws it. Returns
   * false when the edit removed nothing; otherwise call `update` every frame until it
   * returns false, then dispose the model.
   */
  leaveFor(next: ArchitectureSpec): boolean {
    const removedLayer = (layer: number) => layer >= next.layers;
    // The last layer goes first, so a run of removed layers leaves from the end inward.
    const delayOf = (layer: number) =>
      removedLayer(layer) ? growDelay(this.spec.layers - 1 - layer) : 0;
    const instances: GrowingInstance[] = [];
    const matrix = new Matrix4();
    const hidden = new Matrix4().makeScale(0, 0, 0);
    const touched = new Set<InstancedMesh>();
    const sort = (mesh: InstancedMesh, index: number, removed: boolean, delay: number) => {
      touched.add(mesh);
      if (!removed) {
        mesh.setMatrixAt(index, hidden);
        return;
      }
      mesh.getMatrixAt(index, matrix);
      const position = new Vector3();
      const quaternion = new Quaternion();
      const scale = new Vector3();
      matrix.decompose(position, quaternion, scale);
      instances.push({ mesh, index, position, quaternion, scale, delay });
    };
    this.headSlots.forEach(({ layer, slot }, index) => {
      const removed =
        removedLayer(layer) ||
        (slot.kind === 'kv' ? slot.index >= next.kvHeads : slot.index >= next.heads);
      sort(this.headMesh, index, removed, delayOf(layer));
    });
    this.normSlots.forEach((slot, index) => {
      const removed = slot.layer !== null && removedLayer(slot.layer);
      sort(this.normMesh, index, removed, slot.layer === null ? 0 : delayOf(slot.layer));
    });
    for (const { mesh } of this.matrixMeshes) {
      for (let layer = 0; layer < mesh.count; layer += 1)
        sort(mesh, layer, removedLayer(layer), delayOf(layer));
    }
    const after = mlpPointsPerLayer(next.intermediateSize);
    const perLayer = this.neuronsPerLayerCount;
    const sizes = this.neuronPoints.geometry.getAttribute('size') as Float32BufferAttribute;
    const points: Growth['points'] = [];
    for (let point = 0; point < this.neuronLayers.length; point += 1) {
      const layer = this.neuronLayers[point] ?? 0;
      if (removedLayer(layer) || point - layer * perLayer >= after)
        points.push({ index: point, size: sizes.getX(point), delay: delayOf(layer) });
      else sizes.setX(point, 0);
    }
    const layers = new Map<number, number>();
    const labels: Growth['labels'] = [];
    for (let layer = next.layers; layer < this.spec.layers; layer += 1) {
      layers.set(layer, delayOf(layer));
      const tag = this.layerTags.get(layer);
      if (tag) labels.push({ element: tag, delay: delayOf(layer) });
    }
    if (!instances.length && !points.length && !layers.size) return false;

    for (const mesh of touched) mesh.instanceMatrix.needsUpdate = true;
    sizes.needsUpdate = true;
    // What is not leaving is drawn by the next model: the beam, tables, names and notes.
    const keep = new Set<Object3D>([
      this.headMesh,
      this.normMesh,
      this.neuronPoints,
      ...this.matrixMeshes.map((entry) => entry.mesh),
    ]);
    if (this.ringLines.object) keep.add(this.ringLines.object);
    if (this.linkLines.object) keep.add(this.linkLines.object);
    const leavingTags = new Set(labels.map((entry) => entry.element));
    for (const child of this.tower.children) {
      child.visible =
        keep.has(child) || (child instanceof CSS2DObject && leavingTags.has(child.element));
    }
    const lastDelay = Math.max(0, ...instances.map((item) => item.delay), ...layers.values());
    this.growing = null;
    this.leaving = { elapsed: 0, lastDelay, instances, points, layers, labels };
    this.leave(0);
    return true;
  }

  private leave(delta: number): boolean {
    const state = this.leaving;
    if (!state) return false;
    state.elapsed += delta;
    const matrix = new Matrix4();
    const scale = new Vector3();
    const touched = new Set<InstancedMesh>();
    for (const item of state.instances) {
      scale.copy(item.scale).multiplyScalar(shrinkage(state.elapsed, item.delay));
      item.mesh.setMatrixAt(item.index, matrix.compose(item.position, item.quaternion, scale));
      touched.add(item.mesh);
    }
    for (const mesh of touched) mesh.instanceMatrix.needsUpdate = true;
    if (state.points.length) {
      const sizes = this.neuronPoints.geometry.getAttribute('size') as Float32BufferAttribute;
      for (const point of state.points)
        sizes.setX(point.index, point.size * shrinkage(state.elapsed, point.delay));
      sizes.needsUpdate = true;
    }
    for (const { element, delay } of state.labels)
      element.style.opacity = String(Math.min(1, shrinkage(state.elapsed, delay)));
    const factor = (layer: number) => {
      const delay = state.layers.get(layer);
      return delay === undefined ? 0 : shrinkage(state.elapsed, delay);
    };
    this.ringLines.setFactors(factor);
    this.linkLines.setFactors(factor);
    return !shrunk(state.elapsed, state.lastDelay);
  }

  /** Advances growing parts by `delta` seconds; true while some are still growing. */
  update(delta: number): boolean {
    if (this.leaving) return this.leave(delta);
    let fading = false;
    if (this.fade < 1) {
      this.fade = Math.min(1, this.fade + delta / FADE_SECONDS);
      this.applyEmphasis();
      fading = true;
    }
    return this.grow(delta) || fading;
  }

  private grow(delta: number): boolean {
    const state = this.growing;
    if (!state) return false;
    state.elapsed += delta;
    const matrix = new Matrix4();
    const scale = new Vector3();
    const touched = new Set<InstancedMesh>();
    for (const item of state.instances) {
      const amount = Math.max(1e-3, growth(state.elapsed, item.delay));
      scale.copy(item.scale).multiplyScalar(amount);
      item.mesh.setMatrixAt(item.index, matrix.compose(item.position, item.quaternion, scale));
      touched.add(item.mesh);
    }
    for (const mesh of touched) mesh.instanceMatrix.needsUpdate = true;
    if (state.points.length) {
      const sizes = this.neuronPoints.geometry.getAttribute('size') as Float32BufferAttribute;
      for (const point of state.points)
        sizes.setX(point.index, point.size * Math.max(0, growth(state.elapsed, point.delay)));
      sizes.needsUpdate = true;
    }
    for (const { element, delay } of state.labels)
      element.style.opacity = String(Math.min(1, growth(state.elapsed, delay)));
    this.applyLineFactors();
    if (grown(state.elapsed, state.lastDelay)) {
      this.growing = null;
      for (const { element } of state.labels) element.style.opacity = '';
      this.applyLineFactors();
      return false;
    }
    return true;
  }

  private applyLineFactors(): void {
    const { focusLayer, layerLevels, progress, growing } = this;
    const grownBy = (layer: number) => {
      const delay = growing?.layers.get(layer);
      return delay === undefined || !growing
        ? 1
        : Math.min(1, Math.max(0, growth(growing.elapsed, delay)));
    };
    const shown = this.focus;
    const lineFactor = (layer: number, part: 'attention' | 'mlp') => {
      if (shown) {
        if (!shown.keep.some((entry) => partHasLine(entry, layer, part)))
          return 0.18 * (1 - this.fade);
        return shown.lit.some((entry) => partHasLine(entry, layer, part)) ? 1.8 : 1;
      }
      const focus =
        progress !== null
          ? layer === progress
            ? 1.8
            : layer > progress
              ? 0.15
              : 1
          : focusLayer !== null && layer !== focusLayer
            ? 0.2
            : 1;
      const level = layerLevels ? 0.15 + 1.6 * (layerLevels[layer] ?? 0) : 1;
      return focus * level * grownBy(layer);
    };
    this.ringLines.setFactors(lineFactor);
    this.linkLines.setFactors(lineFactor);
  }

  /**
   * Colors each query head by a value from 0 to 1 on a fixed scale, such as how spread
   * out its attention is. Key/value heads dim, since the values belong to query heads.
   * Null returns the heads to their architecture or weight colors.
   */
  setHeadLevels(levels: Map<number, Float32Array> | null): void {
    this.headLevels = levels;
    this.applyHeadWeights();
  }

  /** Brightens each layer's rings by a value from 0 to 1. Null restores them. */
  setLayerLevels(levels: Float32Array | null): void {
    this.layerLevels = levels;
    this.applyLineFactors();
  }

  /**
   * Writes short notes above the residual stream, such as the token the model would
   * predict from each point, each carried on by a line over the layers where it holds.
   */
  setLayerNotes(notes: LayerNote[] | null): void {
    for (const note of this.notes) {
      note.element.remove();
      note.removeFromParent();
    }
    for (const line of this.noteLines) {
      line.removeFromParent();
      line.geometry.dispose();
      (line.material as Material).dispose();
    }
    this.notes = [];
    this.noteLines = [];
    if (!notes) return;
    const { layout } = this;
    const above = -((layout.blocks[0]?.mlp.outerRadius ?? 2) + NOTE_LIFT);
    const along = (state: number) =>
      state === 0 ? layout.embedding.y : (layout.blocks[state - 1]?.y ?? 0) + 0.35;
    notes.forEach(({ from, to, text }, row) => {
      // Alternate two rows so neighboring notes do not overlap.
      const height = above - (row % 2) * NOTE_ROW;
      const note = label(text, 'trainloss-viz-note');
      note.position.set(height, along(from), 0);
      this.tower.add(note);
      this.notes.push(note);
      if (to > from) {
        const geometry = new BufferGeometry().setFromPoints([
          new Vector3(height, along(from), 0),
          new Vector3(height, along(to), 0),
        ]);
        const line = new Line(geometry, lineMaterial(NOTE_COLOR, 0.45));
        // Drawn after the stream, so the note's label covers where it starts.
        line.renderOrder = 2;
        this.tower.add(line);
        this.noteLines.push(line);
      }
    });
  }

  /** Points drawn per layer in the MLP ring. Unit values are bucketed to this count. */
  get neuronsPerLayer(): number {
    return this.neuronsPerLayerCount;
  }

  /**
   * Sets the squared weight norm of each query head and key/value head in a layer.
   * Brightness runs from the smallest to the largest head among all layers set so far.
   */
  setHeadWeights(layer: number, query: Float64Array, kv: Float64Array): void {
    this.headValues.set(layer, { query, kv });
    this.applyHeadWeights();
  }

  /** Sets one value per drawn MLP point in a layer, such as a unit's weight norm. */
  setNeuronValues(layer: number, values: Float32Array): void {
    this.neuronValues.set(layer, values);
    this.applyNeuronValues();
  }

  /** Returns heads and MLP units to their architecture colors. */
  clearWeights(): void {
    this.headValues.clear();
    this.neuronValues.clear();
    this.applyHeadWeights();
    this.applyNeuronValues();
  }

  private applyHeadWeights(): void {
    // Query and key/value heads are scaled separately; their norms are not comparable.
    const range = { query: [Infinity, 0], kv: [Infinity, 0] };
    for (const { query, kv } of this.headValues.values()) {
      for (const value of query) {
        range.query[0] = Math.min(range.query[0]!, Math.sqrt(value));
        range.query[1] = Math.max(range.query[1]!, Math.sqrt(value));
      }
      for (const value of kv) {
        range.kv[0] = Math.min(range.kv[0]!, Math.sqrt(value));
        range.kv[1] = Math.max(range.kv[1]!, Math.sqrt(value));
      }
    }
    const color = new Color();
    if (this.headLevels) {
      const levels = this.headLevels;
      this.headSlots.forEach(({ layer, slot }, index) => {
        const base = this.headBaseColors[index]!;
        const level = slot.kind === 'kv' ? undefined : levels.get(layer)?.[slot.index];
        const intensity = level === undefined ? 0.12 : 0.12 + 1.5 * Math.min(1, Math.max(0, level));
        this.headMesh.setColorAt(index, color.copy(base).multiplyScalar(intensity));
      });
      if (this.headMesh.instanceColor) this.headMesh.instanceColor.needsUpdate = true;
      return;
    }
    this.headSlots.forEach(({ layer, slot }, index) => {
      const base = this.headBaseColors[index]!;
      const values = this.headValues.get(layer);
      const raw = values ? (slot.kind === 'kv' ? values.kv : values.query)[slot.index] : undefined;
      const [low, high] = slot.kind === 'kv' ? range.kv : range.query;
      const spread = high! - low!;
      const intensity =
        raw === undefined ? 1 : 0.12 + 1.5 * (spread > 0 ? (Math.sqrt(raw) - low!) / spread : 1);
      this.headMesh.setColorAt(index, color.copy(base).multiplyScalar(intensity));
    });
    if (this.headMesh.instanceColor) this.headMesh.instanceColor.needsUpdate = true;
  }

  private applyNeuronValues(): void {
    let low = Infinity;
    let high = 0;
    for (const values of this.neuronValues.values()) {
      for (const value of values) {
        low = Math.min(low, value);
        high = Math.max(high, value);
      }
    }
    const spread = high - low;
    const geometry = this.neuronPoints.geometry;
    const colors = geometry.getAttribute('color') as Float32BufferAttribute;
    const sizes = geometry.getAttribute('size') as Float32BufferAttribute;
    const colorArray = colors.array as Float32Array;
    const sizeArray = sizes.array as Float32Array;
    const hot = new Color(0xfff1c9);
    const cold = new Color(0x5c3a12);
    const mixed = new Color();
    const perLayer = this.neuronsPerLayerCount;
    for (let point = 0; point < this.neuronLayers.length; point += 1) {
      const layer = this.neuronLayers[point] ?? 0;
      const values = this.neuronValues.get(layer);
      if (!values) {
        colorArray.set(this.baseNeuronColors.subarray(point * 3, point * 3 + 3), point * 3);
        sizeArray[point] = 0.04;
        continue;
      }
      const value = values[point - layer * perLayer] ?? 0;
      const t = spread > 0 ? Math.min(1, Math.max(0, (value - low) / spread)) : 1;
      mixed.copy(cold).lerp(hot, t);
      colorArray.set([mixed.r, mixed.g, mixed.b], point * 3);
      sizeArray[point] = 0.025 + 0.05 * t;
    }
    colors.needsUpdate = true;
    sizes.needsUpdate = true;
  }

  dispose(): void {
    this.setLayerNotes(null);
    for (const item of this.disposables) item.dispose();
    for (const mesh of [
      this.headMesh,
      this.normMesh,
      ...this.matrixMeshes.map((entry) => entry.mesh),
    ]) {
      mesh.dispose();
    }
    this.group.traverse((object) => {
      if (object instanceof CSS2DObject) object.element.remove();
      const material = (object as { material?: Material | Material[] }).material;
      if (Array.isArray(material)) material.forEach((entry) => entry.dispose());
    });
    this.group.removeFromParent();
  }
}
