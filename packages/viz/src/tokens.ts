import type { ArchitectureSpec } from '@trainloss/models';
import {
  Box3,
  BufferAttribute,
  BufferGeometry,
  Color,
  CubicBezierCurve3,
  Float32BufferAttribute,
  Group,
  InstancedBufferAttribute,
  InstancedMesh,
  LineSegments,
  Matrix4,
  PlaneGeometry,
  Points,
  Vector3,
  type Intersection,
  type Object3D,
} from 'three';
import { CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import type { FitView } from './hologram';
import { PLANE_SIZE } from './layout';
import { lineMaterial, PALETTE, panelMaterial, pointsMaterial } from './materials';

export interface TokenTile {
  id: number;
  text: string;
  special: boolean;
}

export interface TokenStreamOptions {
  pixelRatio?: number;
  onSelect?: (index: number) => void;
}

/** The 3D view draws at most this many tokens; the inspector lists them all. */
export const MAX_TOKEN_TILES = 96;

const PER_ROW = 12;
const TILE = { width: 0.56, height: 0.3, gap: 0.08, rowGap: 0.16 };
const ROW_X = -3.6;
const TOP_Y = -2.3;
const BEAM_SEGMENTS = 32;
/** Looks at the embedding plane from upstream, so tokens read left to right along +z. */
const VIEW_DIRECTION = new Vector3(-1, 0.32, 0.42).normalize();

/** Shows whitespace so that tokens such as " the" and "the" look different. */
export function visibleText(text: string): string {
  return text.replace(/ /g, '·').replace(/\n/g, '⏎').replace(/\t/g, '⇥') || '∅';
}

/**
 * Where a token's row sits on the embedding plane. The plane is drawn as a square grid
 * with one cell per vocabulary entry, filled row by row from the top-left corner.
 */
export function embeddingCell(id: number, vocabSize: number): Vector3 {
  const side = Math.ceil(Math.sqrt(vocabSize));
  const row = Math.floor(id / side);
  const column = id % side;
  const u = ((row + 0.5) / side - 0.5) * PLANE_SIZE;
  const v = ((column + 0.5) / side - 0.5) * PLANE_SIZE;
  // The tower is built along +y and turned onto +x, so its local x becomes world -y.
  return new Vector3(0, -u, v);
}

/**
 * Token tiles in front of the model, each linked by a beam to its row in the embedding
 * plane. A selected token can show its embedding vector entering the residual stream.
 */
export class TokenStream {
  readonly group = new Group();
  private readonly spec: ArchitectureSpec;
  private readonly options: TokenStreamOptions;
  private tiles: InstancedMesh | null = null;
  private beams: LineSegments | null = null;
  private cells: Points | null = null;
  private vector: Points | null = null;
  private labels: CSS2DObject[] = [];
  private tokens: TokenTile[] = [];
  private beamColors = new Float32Array();
  private selected: number | null = null;
  private readonly disposables: { dispose(): void }[] = [];

  constructor(spec: ArchitectureSpec, options: TokenStreamOptions = {}) {
    this.spec = spec;
    this.options = options;
  }

  private tilePosition(index: number, count: number): Vector3 {
    const row = Math.floor(index / PER_ROW);
    const column = index % PER_ROW;
    const inRow = Math.min(PER_ROW, count - row * PER_ROW);
    const width = inRow * TILE.width + (inRow - 1) * TILE.gap;
    return new Vector3(
      ROW_X,
      TOP_Y - row * (TILE.height + TILE.rowGap),
      -width / 2 + column * (TILE.width + TILE.gap) + TILE.width / 2,
    );
  }

  private clear(): void {
    for (const item of this.disposables) item.dispose();
    this.disposables.length = 0;
    this.tiles?.dispose();
    for (const label of this.labels) label.element.remove();
    this.labels = [];
    this.group.clear();
    this.tiles = null;
    this.beams = null;
    this.cells = null;
    this.vector = null;
  }

  private track<T extends { dispose(): void }>(item: T): T {
    this.disposables.push(item);
    return item;
  }

  /** Draws the first `MAX_TOKEN_TILES` tokens. */
  setTokens(all: TokenTile[]): void {
    this.clear();
    const tokens = all.slice(0, MAX_TOKEN_TILES);
    this.tokens = tokens;
    this.selected = null;
    if (!tokens.length) return;
    const count = tokens.length;

    const geometry = this.track(new PlaneGeometry(1, 1));
    geometry.rotateY(-Math.PI / 2);
    geometry.setAttribute('emphasis', new InstancedBufferAttribute(new Float32Array(count), 1));
    const tiles = new InstancedMesh(geometry, this.track(panelMaterial(1)), count);
    const matrix = new Matrix4();
    const beamPositions: number[] = [];
    const cellPositions: number[] = [];
    const color = new Color();

    tokens.forEach((token, index) => {
      const position = this.tilePosition(index, count);
      matrix.makeScale(1, TILE.height, TILE.width).setPosition(position);
      tiles.setMatrixAt(index, matrix);
      tiles.setColorAt(index, token.special ? PALETTE.kv : PALETTE.query);

      const cell = embeddingCell(token.id, this.spec.vocabSize);
      cellPositions.push(cell.x, cell.y, cell.z);
      // Leaves the tile rising toward the plane and enters it along the stream axis.
      const start = position.clone().add(new Vector3(0.02, TILE.height / 2, 0));
      const points = new CubicBezierCurve3(
        start,
        new Vector3(start.x + 0.6, start.y + 1.4, start.z),
        new Vector3(cell.x - 1.6, cell.y, cell.z),
        cell,
      ).getPoints(BEAM_SEGMENTS);
      for (let i = 0; i < points.length - 1; i += 1) {
        const a = points[i]!;
        const b = points[i + 1]!;
        beamPositions.push(a.x, a.y, a.z, b.x, b.y, b.z);
      }

      const tag = new CSS2DObject(document.createElement('div'));
      tag.element.className = 'trainloss-viz-token';
      tag.element.textContent = visibleText(token.text);
      tag.element.title = `ID ${token.id}`;
      tag.element.dataset['index'] = String(index);
      if (this.options.onSelect) {
        tag.element.style.pointerEvents = 'auto';
        tag.element.addEventListener('click', (event) => {
          // The canvas handles its own clicks by picking; this one is already handled.
          event.stopPropagation();
          this.options.onSelect?.(index);
        });
      }
      tag.position.copy(position);
      this.group.add(tag);
      this.labels.push(tag);
    });
    tiles.instanceMatrix.needsUpdate = true;
    tiles.userData['pick'] = 'tokens';
    this.tiles = tiles;
    this.group.add(tiles);

    const beamGeometry = this.track(new BufferGeometry());
    beamGeometry.setAttribute('position', new Float32BufferAttribute(beamPositions, 3));
    // BufferAttribute keeps this array, so later writes to it reach the GPU;
    // Float32BufferAttribute would copy it.
    this.beamColors = new Float32Array(beamPositions.length);
    beamGeometry.setAttribute('color', new BufferAttribute(this.beamColors, 3));
    const beamMaterial = this.track(lineMaterial(0xffffff, 0.55));
    beamMaterial.vertexColors = true;
    this.beams = new LineSegments(beamGeometry, beamMaterial);
    this.group.add(this.beams);

    const cellGeometry = this.track(new BufferGeometry());
    cellGeometry.setAttribute('position', new Float32BufferAttribute(cellPositions, 3));
    const cellColors = new Float32Array(count * 3);
    for (let i = 0; i < count; i += 1) {
      color.copy(tokens[i]!.special ? PALETTE.kv : PALETTE.stream);
      cellColors.set([color.r, color.g, color.b], i * 3);
    }
    cellGeometry.setAttribute('color', new Float32BufferAttribute(cellColors, 3));
    cellGeometry.setAttribute(
      'size',
      new Float32BufferAttribute(new Float32Array(count).fill(0.09), 1),
    );
    cellGeometry.setAttribute('emphasis', new Float32BufferAttribute(new Float32Array(count), 1));
    this.cells = new Points(cellGeometry, this.track(pointsMaterial(this.options.pixelRatio ?? 1)));
    this.group.add(this.cells);
    this.setSelected(null);
  }

  /** Brightens one token's tile, beam and cell; dims the rest. */
  setSelected(index: number | null): void {
    this.selected = index;
    const tiles = this.tiles;
    if (!tiles) return;
    const emphasis = tiles.geometry.getAttribute('emphasis') as InstancedBufferAttribute;
    const cellEmphasis = this.cells?.geometry.getAttribute('emphasis') as Float32BufferAttribute;
    const perBeam = BEAM_SEGMENTS * 2;
    const color = new Color();
    this.tokens.forEach((token, i) => {
      const level = index === null ? 0 : i === index ? 2 : -1;
      emphasis.setX(i, level);
      cellEmphasis?.setX(i, level === 2 ? 1 : level);
      const strength = level === 2 ? 1.4 : level === -1 ? 0.12 : 0.45;
      color.copy(token.special ? PALETTE.kv : PALETTE.query).multiplyScalar(strength);
      for (let v = 0; v < perBeam; v += 1) {
        this.beamColors.set([color.r, color.g, color.b], (i * perBeam + v) * 3);
      }
      this.labels[i]?.element.classList.toggle('is-selected', i === index);
      this.labels[i]?.element.classList.toggle('is-dimmed', index !== null && i !== index);
    });
    emphasis.needsUpdate = true;
    if (cellEmphasis) cellEmphasis.needsUpdate = true;
    const beamColorAttribute = this.beams?.geometry.getAttribute('color') as Float32BufferAttribute;
    if (beamColorAttribute) beamColorAttribute.needsUpdate = true;
  }

  /**
   * Draws an embedding vector as a ring around the residual stream just past the
   * embedding plane: one point per dimension, its radius growing with the magnitude
   * and its color showing the sign.
   */
  setVector(values: Float32Array | null): void {
    if (this.vector) {
      this.group.remove(this.vector);
      this.vector.geometry.dispose();
      (this.vector.material as { dispose(): void }).dispose();
      this.vector = null;
    }
    if (!values || !values.length) return;
    let max = 0;
    for (const value of values) max = Math.max(max, Math.abs(value));
    const positions = new Float32Array(values.length * 3);
    const colors = new Float32Array(values.length * 3);
    const sizes = new Float32Array(values.length);
    values.forEach((value, i) => {
      const angle = (i / values.length) * Math.PI * 2;
      const t = max > 0 ? Math.abs(value) / max : 0;
      const radius = 0.3 + 0.9 * t;
      positions.set([0.45, Math.cos(angle) * radius, Math.sin(angle) * radius], i * 3);
      const tint = value >= 0 ? PALETTE.positive : PALETTE.negative;
      colors.set([tint.r, tint.g, tint.b], i * 3);
      sizes[i] = 0.025 + 0.04 * t;
    });
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new Float32BufferAttribute(colors, 3));
    geometry.setAttribute('size', new Float32BufferAttribute(sizes, 1));
    geometry.setAttribute(
      'emphasis',
      new Float32BufferAttribute(new Float32Array(values.length), 1),
    );
    this.vector = new Points(geometry, pointsMaterial(this.options.pixelRatio ?? 1));
    this.group.add(this.vector);
  }

  get targets(): Object3D[] {
    return this.tiles ? [this.tiles] : [];
  }

  tokenFor(hit: Intersection): number | null {
    return hit.object === this.tiles && hit.instanceId !== undefined ? hit.instanceId : null;
  }

  /** The tokens and the embedding plane, for framing the camera. */
  get bounds(): Box3 {
    const rows = Math.max(1, Math.ceil(this.tokens.length / PER_ROW));
    const width = Math.max(1, Math.min(this.tokens.length, PER_ROW)) * (TILE.width + TILE.gap);
    const bottom = TOP_Y - rows * (TILE.height + TILE.rowGap);
    return new Box3(
      new Vector3(ROW_X, bottom, -Math.max(width, PLANE_SIZE) / 2),
      new Vector3(0, PLANE_SIZE / 2, Math.max(width, PLANE_SIZE) / 2),
    );
  }

  /** How `Hologram.fit` should frame `bounds`: face on from upstream. */
  /** A point above the tiles, where notes about the tokens are written. */
  get top(): Vector3 {
    const box = this.bounds.applyMatrix4(this.group.matrixWorld);
    return new Vector3((box.min.x + box.max.x) / 2, box.max.y + 0.3, 0);
  }

  get view(): FitView {
    return { direction: VIEW_DIRECTION.clone() };
  }

  /** Rows of tiles drawn, which changes the framing. */
  get rows(): number {
    return Math.ceil(this.tokens.length / PER_ROW);
  }

  get selectedIndex(): number | null {
    return this.selected;
  }

  dispose(): void {
    this.setVector(null);
    this.clear();
    this.group.removeFromParent();
  }
}
