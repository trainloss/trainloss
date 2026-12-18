import {
  AdditiveBlending,
  BoxGeometry,
  BufferGeometry,
  Color,
  Euler,
  Float32BufferAttribute,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  LineDashedMaterial,
  LineSegments,
  Matrix4,
  MeshBasicMaterial,
  Points,
  Quaternion,
  Vector3,
  type Intersection,
  type Material,
  type Object3D,
} from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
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

  targetFor(hit: Intersection): NetworkTarget | null {
    if (hit.object !== this.hitMesh || hit.instanceId === undefined) return null;
    const entry = this.layout.hits[hit.instanceId];
    return entry ? { layer: entry.layer, part: entry.part } : null;
  }

  /** The middle of a layer in world space. */
  layerCenter(layer: number): Vector3 {
    return new Vector3(this.layout.centers[layer] ?? 0, 0, 0).applyMatrix4(this.group.matrixWorld);
  }

  /** Brightens the hovered and selected layers or parts. */
  setEmphasis(hover: NetworkTarget | null, selected: NetworkTarget | null): void {
    const level = (layer: number, part: number | null) => {
      if (matches(selected, layer, part)) return 2;
      if (matches(hover, layer, part)) return 1;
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
    const factor = (layer: number, part: number | null) => {
      const value = level(layer, part);
      return value === 2 ? 2.4 : value === 1 ? 1.7 : 1;
    };
    for (const lines of this.lines) lines.setFactors(factor);
    for (const [layer, tag] of this.labels) {
      tag.element.classList.toggle('is-selected', selected?.layer === layer);
    }
  }

  dispose(): void {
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
