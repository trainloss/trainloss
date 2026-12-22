import {
  AdditiveBlending,
  Box3,
  BoxGeometry,
  BufferGeometry,
  Color,
  DataTexture,
  DoubleSide,
  Euler,
  Float32BufferAttribute,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  LineDashedMaterial,
  LineSegments,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  NearestFilter,
  PlaneGeometry,
  Points,
  Quaternion,
  RGBAFormat,
  SRGBColorSpace,
  Vector3,
  type Intersection,
  type Material,
  type Object3D,
} from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { growDelay, grown, growth, shrinkage, shrunk } from './grow';
import { lineMaterial, PALETTE, panelMaterial, pointsMaterial } from './materials';
import type { NetworkLayout, Tone } from './network-layout';

/** A layer of a network, or one part of it: a block, a stacked layer or a time step. */
export interface NetworkTarget {
  layer: number;
  part: number | null;
}

export function sameNetworkTarget(a: NetworkTarget | null, b: NetworkTarget | null): boolean {
  if (!a || !b) return a === b;
  return a.layer === b.layer && a.part === b.part;
}

/** What a zoomed-in view of a network keeps on screen, and what its current step lights. */
export interface NetworkFocus {
  keep: NetworkTarget[];
  lit: NetworkTarget[];
}

/** How long hidden layers take to fade out, in seconds. */
const FADE_SECONDS = 0.35;

/** About half the height of a name written in the scene, in scene units at a usual zoom. */
const LABEL_HALF_HEIGHT = 0.2;

export const TONE_COLORS: Record<Tone, Color> = {
  input: PALETTE.embedding,
  conv: PALETTE.query,
  pool: PALETTE.kv,
  dense: new Color(0xf7d774),
  fixed: new Color(0x8aa4b8),
  embedding: PALETTE.embedding,
  recurrent: PALETTE.kv,
  attention: PALETTE.query,
  cross: new Color(0xc69bff),
  mlp: PALETTE.mlp,
  norm: PALETTE.norm,
  link: PALETTE.stream,
  other: new Color(0x8aa4b8),
};

export interface NetworkOptions {
  pixelRatio?: number;
  /** Called when the name under a layer is clicked. */
  onLabel?: (layer: number) => void;
}

/** A map to paint on one of a layer's panels: values row by row, from the top left. */
export interface MapImage {
  width: number;
  height: number;
  values: Float32Array;
  /** Values this far from zero take the full color. */
  scale: number;
  /**
   * One color channel of a picture, painted from black to that color over the map's own
   * range; without it, values use the diverging ramp: orange below zero, cyan above.
   */
  tint?: 'red' | 'green' | 'blue';
  /** Which map of its layer this is, so a click on it can name the map. */
  index?: number;
}

/** One value on a painted map, where the pointer hit it. */
export interface MapPoint {
  layer: number;
  part: number | null;
  /** The map's index in its layer, and the row and column on it. */
  map: number;
  y: number;
  x: number;
}

const NEGATIVE = new Color(0xf0915a);
const POSITIVE = new Color(0x6fd3ff);
const ZERO = new Color(0x0b0f15);
const TINTS = { red: new Color(0xff5a4f), green: new Color(0x52e07f), blue: new Color(0x4f8bff) };

/** The diverging ramp the app's 2D views use, as RGB bytes. */
function rampColor(value: number, scale: number, out: Color): Color {
  const t = Math.max(-1, Math.min(1, scale ? value / scale : 0));
  return out.copy(ZERO).lerp(t < 0 ? NEGATIVE : POSITIVE, Math.sqrt(Math.abs(t)));
}

/** A texture for a map, its top row drawn at the top of the panel. */
function mapTexture(image: MapImage): DataTexture {
  const { width, height, values } = image;
  const bytes = new Uint8Array(width * height * 4);
  const color = new Color();
  let low = Infinity;
  let high = -Infinity;
  if (image.tint) {
    for (const value of values) {
      low = Math.min(low, value);
      high = Math.max(high, value);
    }
  }
  for (let row = 0; row < height; row += 1) {
    // Texture rows run from the bottom up.
    const target = height - 1 - row;
    for (let column = 0; column < width; column += 1) {
      const value = values[row * width + column] ?? 0;
      if (image.tint) {
        const t = high > low ? (value - low) / (high - low) : 0;
        color.copy(ZERO).lerp(TINTS[image.tint], t);
      } else {
        rampColor(value, image.scale, color);
      }
      const at = (target * width + column) * 4;
      bytes[at] = Math.round(color.r * 255);
      bytes[at + 1] = Math.round(color.g * 255);
      bytes[at + 2] = Math.round(color.b * 255);
      bytes[at + 3] = 255;
    }
  }
  const texture = new DataTexture(bytes, width, height, RGBAFormat);
  texture.magFilter = NearestFilter;
  texture.minFilter = NearestFilter;
  texture.colorSpace = SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

/** Whether an element of `layer`/`part` belongs to `target`. */
function matches(target: NetworkTarget | null, layer: number, part: number | null): boolean {
  if (!target || target.layer !== layer) return false;
  return target.part === null || part === null || target.part === part;
}

/** Lines whose brightness follows the emphasis of the layer each one belongs to. */
class TaggedLines {
  private readonly owners: { layer: number; part: number | null }[] = [];
  private base = new Float32Array();
  readonly object: LineSegments;

  constructor(
    segments: NetworkLayout['segments'],
    opacity: number,
    track: <T extends { dispose(): void }>(item: T) => T,
  ) {
    const positions: number[] = [];
    const colors: number[] = [];
    for (const segment of segments) {
      const color = TONE_COLORS[segment.tone];
      positions.push(...segment.a, ...segment.b);
      colors.push(color.r, color.g, color.b, color.r, color.g, color.b);
      this.owners.push({ layer: segment.layer, part: segment.part });
    }
    const geometry = track(new BufferGeometry());
    geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
    this.base = new Float32Array(colors);
    geometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
    const material = track(lineMaterial(0xffffff, opacity));
    material.vertexColors = true;
    this.object = new LineSegments(geometry, material);
  }

  setFactors(factor: (layer: number, part: number | null) => number): void {
    const attribute = this.object.geometry.getAttribute('color') as Float32BufferAttribute;
    const array = attribute.array as Float32Array;
    this.owners.forEach(({ layer, part }, segment) => {
      const scale = factor(layer, part);
      for (let i = segment * 6; i < segment * 6 + 6; i += 1) array[i] = (this.base[i] ?? 0) * scale;
    });
    attribute.needsUpdate = true;
  }
}

/** A network's layout and the name of each of its layers, to tell what an edit added. */
export interface NetworkBuild {
  layout: NetworkLayout;
  keys: readonly string[];
}

function label(text: string, className: string): CSS2DObject {
  const element = document.createElement('div');
  element.className = className;
  element.textContent = text;
  return new CSS2DObject(element);
}

/**
 * Draws a `NetworkLayout`: feature maps as stacks of panels, units as points, and
 * connections, recurrence and shortcuts as lines. A few instanced draws cover the
 * whole network, however many layers it has.
 */
export class NetworkModel {
  readonly group = new Group();
  readonly layout: NetworkLayout;

  private readonly disposables: { dispose(): void }[] = [];
  private readonly sheetOwners: { layer: number; part: number | null }[];
  private readonly pointOwners: { layer: number; part: number | null }[] = [];
  private readonly sheetMesh: InstancedMesh | null = null;
  private readonly pointCloud: Points | null = null;
  private readonly hitMesh: InstancedMesh;
  private readonly lines: TaggedLines[] = [];
  private readonly labels = new Map<number, CSS2DObject>();
  /** Painted maps by `layer:part`, each a plane on one panel. */
  private readonly painted = new Map<string, Mesh[]>();
  private pointBase: Float32Array | null = null;
  private hover: NetworkTarget | null = null;
  private selected: NetworkTarget | null = null;
  private active: NetworkTarget | null = null;
  private readonly layerLabels: { layer: number; element: HTMLElement }[] = [];
  /** Names over groups of layers, and the dashed rails between layers. */
  private readonly groupLabels: HTMLElement[] = [];
  private rails: LineSegments | null = null;
  private focus: NetworkFocus | null = null;
  private fade = 1;
  private growing: {
    elapsed: number;
    lastDelay: number;
    sheets: { index: number; matrix: Matrix4; delay: number }[];
    points: { index: number; size: number; delay: number }[];
    layers: Map<number, number>;
  } | null = null;
  /** Parts an edit removed, shrinking away before the network is disposed. */
  private leaving: {
    elapsed: number;
    lastDelay: number;
    sheets: { index: number; matrix: Matrix4; delay: number }[];
    points: { index: number; size: number; delay: number }[];
    layers: Map<number, number>;
  } | null = null;

  constructor(layout: NetworkLayout, options: NetworkOptions = {}) {
    this.layout = layout;
    const matrix = new Matrix4();
    const rotation = new Quaternion();
    const euler = new Euler();
    const position = new Vector3();
    const scale = new Vector3();

    this.sheetOwners = layout.sheets.map(({ layer, part }) => ({ layer, part }));
    if (layout.sheets.length) {
      const geometry = this.track(new BoxGeometry(1, 1, 1));
      geometry.setAttribute(
        'emphasis',
        new InstancedBufferAttribute(new Float32Array(layout.sheets.length), 1),
      );
      const mesh = new InstancedMesh(
        geometry,
        this.track(panelMaterial(0.9)),
        layout.sheets.length,
      );
      layout.sheets.forEach((sheet, index) => {
        position.set(...sheet.center);
        rotation.setFromEuler(euler.set(sheet.angle, 0, 0));
        scale.set(...sheet.size);
        mesh.setMatrixAt(index, matrix.compose(position, rotation, scale));
        const color = TONE_COLORS[sheet.tone].clone();
        if (sheet.dim) color.multiplyScalar(0.55);
        mesh.setColorAt(index, color);
      });
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      this.group.add(mesh);
      this.sheetMesh = mesh;
    }

    const pointCount = layout.points.reduce((sum, set) => sum + set.positions.length / 3, 0);
    if (pointCount) {
      const positions = new Float32Array(pointCount * 3);
      const colors = new Float32Array(pointCount * 3);
      const sizes = new Float32Array(pointCount);
      let offset = 0;
      for (const set of layout.points) {
        const color = TONE_COLORS[set.tone];
        positions.set(set.positions, offset * 3);
        const count = set.positions.length / 3;
        for (let i = 0; i < count; i += 1) {
          colors.set([color.r, color.g, color.b], (offset + i) * 3);
          sizes[offset + i] = set.size;
          this.pointOwners.push({ layer: set.layer, part: set.part });
        }
        offset += count;
      }
      const geometry = this.track(new BufferGeometry());
      geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
      geometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
      geometry.setAttribute('size', new Float32BufferAttribute(sizes, 1));
      geometry.setAttribute(
        'emphasis',
        new Float32BufferAttribute(new Float32Array(pointCount), 1),
      );
      const cloud = new Points(geometry, this.track(pointsMaterial(options.pixelRatio ?? 1, 0.8)));
      this.group.add(cloud);
      this.pointCloud = cloud;
      this.pointBase = colors.slice();
    }

    const solid = layout.segments.filter((segment) => !segment.dashed);
    const structure = solid.filter((segment) => !segment.faint);
    const faint = solid.filter((segment) => segment.faint);
    for (const [segments, opacity] of [
      [structure, 0.55],
      [faint, 0.07],
    ] as const) {
      if (!segments.length) continue;
      const lines = new TaggedLines(segments, opacity, this.track.bind(this));
      this.lines.push(lines);
      this.group.add(lines.object);
    }

    const dashed = layout.segments.filter((segment) => segment.dashed);
    if (dashed.length) {
      const positions: number[] = [];
      const colors: number[] = [];
      for (const segment of dashed) {
        const color = TONE_COLORS[segment.tone];
        positions.push(...segment.a, ...segment.b);
        colors.push(color.r, color.g, color.b, color.r, color.g, color.b);
      }
      const geometry = this.track(new BufferGeometry());
      geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
      geometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
      const material = this.track(
        new LineDashedMaterial({
          vertexColors: true,
          dashSize: 0.16,
          gapSize: 0.11,
          transparent: true,
          opacity: 0.5,
          depthWrite: false,
          fog: false,
          blending: AdditiveBlending,
        }),
      );
      const rails = new LineSegments(geometry, material);
      rails.computeLineDistances();
      this.group.add(rails);
      this.rails = rails;
    }

    // Invisible boxes are what the pointer hits, so thin panels and points are easy to pick.
    const hitGeometry = this.track(new BoxGeometry(1, 1, 1));
    const hitMaterial = this.track(new MeshBasicMaterial({ visible: false }));
    this.hitMesh = new InstancedMesh(hitGeometry, hitMaterial, Math.max(layout.hits.length, 1));
    this.hitMesh.count = layout.hits.length;
    layout.hits.forEach((hit, index) => {
      position.set(...hit.center);
      rotation.identity();
      scale.set(...hit.size);
      this.hitMesh.setMatrixAt(index, matrix.compose(position, rotation, scale));
    });
    this.hitMesh.instanceMatrix.needsUpdate = true;
    this.hitMesh.computeBoundingSphere();
    this.group.add(this.hitMesh);

    for (const entry of layout.labels) {
      const tag = label(
        entry.text,
        entry.kind === 'group' ? 'trainloss-viz-label' : 'trainloss-viz-layer',
      );
      tag.position.set(...entry.position);
      if (entry.layer !== null) this.layerLabels.push({ layer: entry.layer, element: tag.element });
      else this.groupLabels.push(tag.element);
      if (entry.kind === 'layer' && entry.layer !== null && options.onLabel) {
        const layer = entry.layer;
        tag.element.style.pointerEvents = 'auto';
        tag.element.addEventListener('click', (event) => {
          // The canvas under the label would otherwise take the click as a miss.
          event.stopPropagation();
          options.onLabel?.(layer);
        });
        this.labels.set(layer, tag);
      }
      this.group.add(tag);
    }
  }

  private track<T extends { dispose(): void }>(item: T): T {
    this.disposables.push(item);
    return item;
  }

  /** Objects the pointer can hit. */
  get targets(): Object3D[] {
    return [this.hitMesh];
  }

  /**
   * Grows in what this network has and the previous build did not: layers with a new
   * name, and panels or units past the count a layer had. Call `update` every frame until
   * it returns false.
   */
  growFrom(previous: NetworkBuild, keys: readonly string[]): void {
    const before = new Map<string, { sheets: number; points: number }>();
    const slot = (key: string, part: number | null) => `${key}\u0000${part ?? ''}`;
    for (const sheet of previous.layout.sheets) {
      const key = slot(previous.keys[sheet.layer] ?? '', sheet.part);
      const entry = before.get(key) ?? { sheets: 0, points: 0 };
      entry.sheets += 1;
      before.set(key, entry);
    }
    for (const set of previous.layout.points) {
      const key = slot(previous.keys[set.layer] ?? '', set.part);
      const entry = before.get(key) ?? { sheets: 0, points: 0 };
      entry.points += set.positions.length / 3;
      before.set(key, entry);
    }
    const known = new Set(previous.keys);
    const layers = new Map<number, number>();
    let order = 0;
    keys.forEach((key, layer) => {
      if (!known.has(key)) layers.set(layer, growDelay(order++));
    });
    const delayOf = (layer: number) => layers.get(layer) ?? 0;

    const sheets: NonNullable<typeof this.growing>['sheets'] = [];
    const seen = new Map<string, number>();
    this.layout.sheets.forEach((sheet, index) => {
      const key = slot(keys[sheet.layer] ?? '', sheet.part);
      const ordinal = seen.get(key) ?? 0;
      seen.set(key, ordinal + 1);
      if (layers.has(sheet.layer) || ordinal >= (before.get(key)?.sheets ?? 0)) {
        const matrix = new Matrix4();
        this.sheetMesh?.getMatrixAt(index, matrix);
        sheets.push({ index, matrix, delay: delayOf(sheet.layer) });
      }
    });
    const points: NonNullable<typeof this.growing>['points'] = [];
    if (this.pointCloud) {
      const sizes = this.pointCloud.geometry.getAttribute('size') as Float32BufferAttribute;
      let offset = 0;
      const counted = new Map<string, number>();
      for (const set of this.layout.points) {
        const key = slot(keys[set.layer] ?? '', set.part);
        const count = set.positions.length / 3;
        const start = counted.get(key) ?? 0;
        counted.set(key, start + count);
        const had = layers.has(set.layer) ? 0 : (before.get(key)?.points ?? 0);
        for (let i = 0; i < count; i += 1) {
          if (start + i >= had)
            points.push({
              index: offset + i,
              size: sizes.getX(offset + i),
              delay: delayOf(set.layer),
            });
        }
        offset += count;
      }
    }
    if (!sheets.length && !points.length && !layers.size) return;
    const lastDelay = Math.max(0, ...layers.values());
    this.growing = { elapsed: 0, lastDelay, sheets, points, layers };
    this.update(0);
  }

  /**
   * Shrinks away what this network has and `next` does not, the reverse of `growFrom`:
   * layers whose name is gone, and panels or units past the count a layer keeps. `keys`
   * names this network's own layers. Everything else is hidden at once, since the network
   * built for `next` draws it. Returns false when the edit removed nothing; otherwise call
   * `update` every frame until it returns false, then dispose the network.
   */
  leaveFor(next: NetworkBuild, keys: readonly string[]): boolean {
    const slot = (key: string, part: number | null) => `${key}\u0000${part ?? ''}`;
    const after = new Map<string, { sheets: number; points: number }>();
    for (const sheet of next.layout.sheets) {
      const key = slot(next.keys[sheet.layer] ?? '', sheet.part);
      const entry = after.get(key) ?? { sheets: 0, points: 0 };
      entry.sheets += 1;
      after.set(key, entry);
    }
    for (const set of next.layout.points) {
      const key = slot(next.keys[set.layer] ?? '', set.part);
      const entry = after.get(key) ?? { sheets: 0, points: 0 };
      entry.points += set.positions.length / 3;
      after.set(key, entry);
    }
    const kept = new Set(next.keys);
    const layers = new Map<number, number>();
    let order = 0;
    // The last removed layer goes first, so a run of them leaves from the end inward.
    for (let layer = keys.length - 1; layer >= 0; layer -= 1) {
      if (!kept.has(keys[layer] ?? '')) layers.set(layer, growDelay(order++));
    }
    const delayOf = (layer: number) => layers.get(layer) ?? 0;

    const sheets: NonNullable<typeof this.leaving>['sheets'] = [];
    const hidden = new Matrix4().makeScale(0, 0, 0);
    const seen = new Map<string, number>();
    this.layout.sheets.forEach((sheet, index) => {
      const key = slot(keys[sheet.layer] ?? '', sheet.part);
      const ordinal = seen.get(key) ?? 0;
      seen.set(key, ordinal + 1);
      if (layers.has(sheet.layer) || ordinal >= (after.get(key)?.sheets ?? 0)) {
        const matrix = new Matrix4();
        this.sheetMesh?.getMatrixAt(index, matrix);
        sheets.push({ index, matrix, delay: delayOf(sheet.layer) });
      } else this.sheetMesh?.setMatrixAt(index, hidden);
    });
    const points: NonNullable<typeof this.leaving>['points'] = [];
    if (this.pointCloud) {
      const sizes = this.pointCloud.geometry.getAttribute('size') as Float32BufferAttribute;
      let offset = 0;
      const counted = new Map<string, number>();
      for (const set of this.layout.points) {
        const key = slot(keys[set.layer] ?? '', set.part);
        const count = set.positions.length / 3;
        const start = counted.get(key) ?? 0;
        counted.set(key, start + count);
        const keeps = layers.has(set.layer) ? 0 : (after.get(key)?.points ?? 0);
        for (let i = 0; i < count; i += 1) {
          if (start + i >= keeps) {
            points.push({
              index: offset + i,
              size: sizes.getX(offset + i),
              delay: delayOf(set.layer),
            });
          } else sizes.setX(offset + i, 0);
        }
        offset += count;
      }
      sizes.needsUpdate = true;
    }
    if (!sheets.length && !points.length && !layers.size) return false;

    if (this.sheetMesh) this.sheetMesh.instanceMatrix.needsUpdate = true;
    // What is not leaving is drawn by the next network: rails, names and painted maps.
    const leavingTags = new Set(
      this.layerLabels.filter((entry) => layers.has(entry.layer)).map((entry) => entry.element),
    );
    const keep = new Set<Object3D>(this.lines.map((lines) => lines.object));
    if (this.sheetMesh) keep.add(this.sheetMesh);
    if (this.pointCloud) keep.add(this.pointCloud);
    for (const child of this.group.children) {
      child.visible =
        keep.has(child) || (child instanceof CSS2DObject && leavingTags.has(child.element));
    }
    for (const meshes of this.painted.values()) for (const mesh of meshes) mesh.visible = false;
    const lastDelay = Math.max(0, ...layers.values());
    this.growing = null;
    this.leaving = { elapsed: 0, lastDelay, sheets, points, layers };
    this.leave(0);
    return true;
  }

  private leave(delta: number): boolean {
    const state = this.leaving;
    if (!state) return false;
    state.elapsed += delta;
    if (this.sheetMesh && state.sheets.length) {
      const position = new Vector3();
      const rotation = new Quaternion();
      const scale = new Vector3();
      const matrix = new Matrix4();
      for (const sheet of state.sheets) {
        sheet.matrix.decompose(position, rotation, scale);
        scale.multiplyScalar(shrinkage(state.elapsed, sheet.delay));
        this.sheetMesh.setMatrixAt(sheet.index, matrix.compose(position, rotation, scale));
      }
      this.sheetMesh.instanceMatrix.needsUpdate = true;
    }
    if (this.pointCloud && state.points.length) {
      const sizes = this.pointCloud.geometry.getAttribute('size') as Float32BufferAttribute;
      for (const point of state.points)
        sizes.setX(point.index, point.size * shrinkage(state.elapsed, point.delay));
      sizes.needsUpdate = true;
    }
    for (const { layer, element } of this.layerLabels) {
      const delay = state.layers.get(layer);
      if (delay !== undefined)
        element.style.opacity = String(Math.min(1, shrinkage(state.elapsed, delay)));
    }
    const factor = (layer: number) => {
      const delay = state.layers.get(layer);
      return delay === undefined ? 0 : shrinkage(state.elapsed, delay);
    };
    for (const lines of this.lines) lines.setFactors(factor);
    return !shrunk(state.elapsed, state.lastDelay);
  }

  /** Advances growing and fading parts by `delta` seconds; true while some still move. */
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

  /**
   * Shows some layers alone: the others fade away, and `focus.lit` lights up like the
   * step of a pass. Null shows the whole network again.
   */
  setFocus(focus: NetworkFocus | null): void {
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

  /** A box around some layers or parts, in world space: what the camera frames to zoom in. */
  focusBox(targets: NetworkTarget[]): Box3 {
    const box = new Box3();
    for (const target of targets) {
      const part = this.layersBox(target.layer, target.layer);
      if (!part.isEmpty()) box.union(part);
    }
    return box;
  }

  private grow(delta: number): boolean {
    const state = this.growing;
    if (!state) return false;
    state.elapsed += delta;
    if (this.sheetMesh && state.sheets.length) {
      const position = new Vector3();
      const rotation = new Quaternion();
      const scale = new Vector3();
      const matrix = new Matrix4();
      for (const sheet of state.sheets) {
        sheet.matrix.decompose(position, rotation, scale);
        scale.multiplyScalar(Math.max(1e-3, growth(state.elapsed, sheet.delay)));
        this.sheetMesh.setMatrixAt(sheet.index, matrix.compose(position, rotation, scale));
      }
      this.sheetMesh.instanceMatrix.needsUpdate = true;
    }
    if (this.pointCloud && state.points.length) {
      const sizes = this.pointCloud.geometry.getAttribute('size') as Float32BufferAttribute;
      for (const point of state.points)
        sizes.setX(point.index, point.size * Math.max(0, growth(state.elapsed, point.delay)));
      sizes.needsUpdate = true;
    }
    for (const { layer, element } of this.layerLabels) {
      const delay = state.layers.get(layer);
      if (delay !== undefined)
        element.style.opacity = String(Math.min(1, growth(state.elapsed, delay)));
    }
    this.applyEmphasis();
    if (grown(state.elapsed, state.lastDelay)) {
      this.growing = null;
      for (const { element } of this.layerLabels) element.style.opacity = '';
      this.applyEmphasis();
      return false;
    }
    return true;
  }

  targetFor(hit: Intersection): NetworkTarget | null {
    if (hit.object !== this.hitMesh || hit.instanceId === undefined) return null;
    const entry = this.layout.hits[hit.instanceId];
    return entry ? { layer: entry.layer, part: entry.part } : null;
  }

  /** The middle of a layer in world space. */
  layerCenter(layer: number): Vector3 {
    return new Vector3(this.layout.centers[layer] ?? 0, 0, 0).applyMatrix4(this.group.matrixWorld);
  }

  /** A point just above a layer, where notes about it are written. */
  layerTop(layer: number): Vector3 {
    const box = this.layersBox(layer, layer);
    const center = box.isEmpty() ? this.layerCenter(layer) : box.getCenter(new Vector3());
    return new Vector3(center.x, (box.isEmpty() ? 0 : box.max.y) + 0.3, center.z);
  }

  /** A box around the layers from `from` to `to` and the group names over them, in world space. */
  layersBox(from: number, to: number): Box3 {
    const box = new Box3();
    const point = new Vector3();
    let left = Infinity;
    let right = -Infinity;
    for (const hit of this.layout.hits) {
      if (hit.layer < from || hit.layer > to) continue;
      left = Math.min(left, hit.center[0] - hit.size[0] / 2);
      right = Math.max(right, hit.center[0] + hit.size[0] / 2);
      for (const sign of [-0.5, 0.5]) {
        point.set(
          hit.center[0] + sign * hit.size[0],
          hit.center[1] + sign * hit.size[1],
          hit.center[2] + sign * hit.size[2],
        );
        box.expandByPoint(point.clone().applyMatrix4(this.group.matrixWorld));
      }
    }
    // A group's name stands over its layers, higher than any of them.
    for (const entry of this.layout.labels) {
      if (!entry.span || entry.span[1] < left || entry.span[0] > right) continue;
      point.set(entry.position[0], entry.position[1] + LABEL_HALF_HEIGHT, entry.position[2]);
      box.expandByPoint(point.applyMatrix4(this.group.matrixWorld));
    }
    return box;
  }

  /** A box around the whole network and the names over it, in world space. */
  bounds(): Box3 {
    this.group.updateMatrixWorld(true);
    return new Box3().setFromObject(this.group).union(this.layersBox(-Infinity, Infinity));
  }

  /** Brightens the hovered and selected layers or parts. */
  setEmphasis(hover: NetworkTarget | null, selected: NetworkTarget | null): void {
    this.hover = hover;
    this.selected = selected;
    this.applyEmphasis();
  }

  /**
   * Marks the layer or part a pass is at: it lights up like a selection, and the layers
   * the pass has not reached yet dim.
   */
  setActive(active: NetworkTarget | null): void {
    this.active = active;
    this.applyEmphasis();
  }

  /** Panels per layer and part, in the order the layout draws them. */
  private sheetsOf(layer: number, part: number | null) {
    return this.layout.sheets.filter(
      (sheet) =>
        sheet.layer === layer && (part === null || sheet.part === null || sheet.part === part),
    );
  }

  /**
   * Paints maps on a layer's panels, such as the feature maps a pass produced there. A
   * layer draws at most a few panels, so when there are more maps than panels each panel
   * shows maps spread evenly through the stack.
   */
  setMaps(layer: number, part: number | null, images: readonly MapImage[]): void {
    this.clearMaps(layer, part);
    const sheets = this.sheetsOf(layer, part);
    if (!sheets.length || !images.length) return;
    const meshes: Mesh[] = [];
    sheets.forEach((sheet, index) => {
      const pick =
        sheets.length === 1 || images.length === 1
          ? 0
          : Math.round((index * (images.length - 1)) / (sheets.length - 1));
      const image = images[Math.min(images.length - 1, pick)]!;
      const geometry = new PlaneGeometry(sheet.size[2], sheet.size[1]);
      // The plane faces along the flow, like the panel it covers.
      geometry.rotateY(-Math.PI / 2);
      const texture = mapTexture(image);
      const material = new MeshBasicMaterial({
        map: texture,
        side: DoubleSide,
        transparent: true,
        opacity: 0.92,
        depthWrite: false,
        fog: false,
      });
      const mesh = new Mesh(geometry, material);
      mesh.position.set(...sheet.center);
      mesh.rotation.set(sheet.angle, 0, 0);
      mesh.renderOrder = 2;
      mesh.userData = {
        layer,
        part,
        map: image.index ?? pick,
        width: image.width,
        height: image.height,
      };
      this.group.add(mesh);
      meshes.push(mesh);
    });
    this.painted.set(`${layer}:${part ?? ''}`, meshes);
    if (this.focus && !this.focus.keep.some((target) => matches(target, layer, part)))
      for (const mesh of meshes) mesh.visible = false;
  }

  /** The painted maps on screen, which the pointer can hit to pick one value. */
  get mapTargets(): Mesh[] {
    return [...this.painted.values()].flat().filter((mesh) => mesh.visible);
  }

  /** The value of a painted map under a hit, or null when the hit is not on a map. */
  mapPointFor(hit: Intersection): MapPoint | null {
    const data = hit.object.userData as Partial<MapPoint & { width: number; height: number }>;
    if (!hit.uv || data.map === undefined || !data.width || !data.height) return null;
    // Texture rows run from the bottom up.
    const x = Math.min(data.width - 1, Math.max(0, Math.floor(hit.uv.x * data.width)));
    const y = Math.min(data.height - 1, Math.max(0, Math.floor((1 - hit.uv.y) * data.height)));
    return { layer: data.layer!, part: data.part ?? null, map: data.map, y, x };
  }

  /** Colors a layer's units by value, on the diverging ramp. */
  setUnits(layer: number, part: number | null, values: Float32Array, scale: number): void {
    if (!this.pointCloud || !this.pointBase) return;
    const attribute = this.pointCloud.geometry.getAttribute('color') as Float32BufferAttribute;
    const array = attribute.array as Float32Array;
    const owned: number[] = [];
    this.pointOwners.forEach((owner, index) => {
      if (owner.layer === layer && (part === null || owner.part === null || owner.part === part))
        owned.push(index);
    });
    if (!owned.length || !values.length) return;
    const color = new Color();
    owned.forEach((point, at) => {
      const unit = Math.min(values.length - 1, Math.floor((at * values.length) / owned.length));
      rampColor(values[unit]!, scale, color);
      // A unit at zero stays faintly visible in its layer's color.
      const base = new Color(
        this.pointBase![point * 3]!,
        this.pointBase![point * 3 + 1]!,
        this.pointBase![point * 3 + 2]!,
      ).multiplyScalar(0.25);
      array[point * 3] = Math.max(color.r, base.r);
      array[point * 3 + 1] = Math.max(color.g, base.g);
      array[point * 3 + 2] = Math.max(color.b, base.b);
    });
    attribute.needsUpdate = true;
  }

  /** Removes painted maps and unit colors, from one layer or from all of them. */
  clearMaps(layer?: number, part?: number | null): void {
    for (const [key, meshes] of this.painted) {
      if (layer !== undefined && key !== `${layer}:${part ?? ''}`) continue;
      for (const mesh of meshes) {
        mesh.geometry.dispose();
        const material = mesh.material as MeshBasicMaterial;
        material.map?.dispose();
        material.dispose();
        mesh.removeFromParent();
      }
      this.painted.delete(key);
    }
    if (this.pointCloud && this.pointBase) {
      const attribute = this.pointCloud.geometry.getAttribute('color') as Float32BufferAttribute;
      const array = attribute.array as Float32Array;
      if (layer === undefined) array.set(this.pointBase);
      else {
        this.pointOwners.forEach((owner, point) => {
          if (owner.layer !== layer) return;
          if (part !== undefined && part !== null && owner.part !== null && owner.part !== part)
            return;
          array.set(this.pointBase!.subarray(point * 3, point * 3 + 3), point * 3);
        });
      }
      attribute.needsUpdate = true;
    }
  }

  private applyEmphasis(): void {
    const { hover, selected, active, focus } = this;
    const hidden = -2 - this.fade;
    const kept = (layer: number, part: number | null) =>
      !focus || focus.keep.some((target) => matches(target, layer, part));
    const level = (layer: number, part: number | null) => {
      if (focus) {
        if (!kept(layer, part)) return hidden;
        if (matches(hover, layer, part)) return 1;
        return focus.lit.some((target) => matches(target, layer, part)) ? 2 : 0;
      }
      if (matches(selected, layer, part)) return 2;
      if (matches(active, layer, part)) return 2;
      if (matches(hover, layer, part)) return 1;
      // Ahead of the pass, layers wait in the dark.
      if (active && layer > active.layer) return -1;
      return 0;
    };

    if (this.sheetMesh) {
      const emphasis = this.sheetMesh.geometry.getAttribute('emphasis') as InstancedBufferAttribute;
      this.sheetOwners.forEach(({ layer, part }, index) =>
        emphasis.setX(index, level(layer, part)),
      );
      emphasis.needsUpdate = true;
    }
    if (this.pointCloud) {
      const emphasis = this.pointCloud.geometry.getAttribute('emphasis') as Float32BufferAttribute;
      this.pointOwners.forEach(({ layer, part }, index) =>
        emphasis.setX(index, level(layer, part)),
      );
      emphasis.needsUpdate = true;
    }
    const growing = this.growing;
    const grownBy = (layer: number) => {
      const delay = growing?.layers.get(layer);
      return delay === undefined || !growing
        ? 1
        : Math.min(1, Math.max(0, growth(growing.elapsed, delay)));
    };
    const factor = (layer: number, part: number | null) => {
      const value = level(layer, part);
      const scale =
        value === 2
          ? 2.4
          : value === 1
            ? 1.7
            : value < -1.5
              ? 0.25 * Math.min(1, Math.max(0, value + 3))
              : value === -1
                ? 0.25
                : 1;
      return scale * grownBy(layer);
    };
    for (const lines of this.lines) lines.setFactors(factor);
    for (const [layer, tag] of this.labels) {
      tag.element.classList.toggle('is-selected', selected?.layer === layer);
      tag.element.classList.toggle('is-active', active?.layer === layer);
    }
    // Painted maps, names and rails outside the shown layers go with them.
    for (const [key, meshes] of this.painted) {
      const [layer, part] = key.split(':');
      const shown = kept(Number(layer), part ? Number(part) : null);
      for (const mesh of meshes) mesh.visible = shown || this.fade < 0.5;
    }
    if (focus || this.growing === null) {
      for (const { layer, element } of this.layerLabels)
        element.style.opacity = !focus || kept(layer, null) ? '' : '0';
    }
    for (const element of this.groupLabels) element.style.opacity = focus ? '0' : '';
    if (this.rails) this.rails.visible = !focus;
  }

  dispose(): void {
    this.clearMaps();
    for (const item of this.disposables) item.dispose();
    this.sheetMesh?.dispose();
    this.hitMesh.dispose();
    this.group.traverse((object) => {
      if (object instanceof CSS2DObject) object.element.remove();
      const material = (object as { material?: Material | Material[] }).material;
      if (Array.isArray(material)) material.forEach((entry) => entry.dispose());
    });
    this.group.removeFromParent();
  }
}
