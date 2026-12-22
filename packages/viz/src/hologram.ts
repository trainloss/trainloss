import {
  Box3,
  Color,
  Fog,
  GridHelper,
  MathUtils,
  PerspectiveCamera,
  Raycaster,
  Scene,
  Timer,
  Vector2,
  Vector3,
  WebGLRenderer,
  type Intersection,
  type Object3D,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DObject, CSS2DRenderer } from 'three/addons/renderers/CSS2DRenderer.js';
import { fitDistance } from './framing';
import { PALETTE } from './materials';

/** The scene background. */
export const BACKGROUND = 0x0b0e13;

/** Looks down the stream from beside the input end, slightly from above. */
const VIEW_DIRECTION = new Vector3(-0.5, 0.42, 0.76).normalize();

/**
 * Looks at the stream from its side, a little from above and toward the input end, so a
 * whole model reads from left to right with every layer in view.
 */
export const SIDE_VIEW = new Vector3(-0.2, 0.36, 0.91).normalize();

export interface FitView {
  /** From the center of the box toward the camera. Defaults to a three-quarter angle. */
  direction?: Vector3;
  /** Camera distance as a multiple of the closest distance that shows the whole box. */
  margin?: number;
  /**
   * Keeps a band across the top of the view clear for the notes in the scene, as tall as
   * they are, and frames the box below it. The notes stand in the band.
   */
  roomForNotes?: boolean;
}

/** Pixels along each edge of the canvas that panels cover; the model frames in the rest. */
export interface Insets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

const NO_INSETS: Insets = { top: 0, right: 0, bottom: 0, left: 0 };

/**
 * A place in the scene that HTML follows, such as notes written beside the part of the
 * model a pass is at. Moving it glides there over a few frames.
 */
export interface SceneAnchor {
  /** The element placed at the anchor; render into it. */
  readonly element: HTMLDivElement;
  moveTo(position: Vector3, animate?: boolean): void;
  setVisible(visible: boolean): void;
  dispose(): void;
}

/** A note in the scene: the element the label renderer places, and the content in it. */
interface PlacedAnchor {
  outer: HTMLDivElement;
  content: HTMLDivElement;
  /** How far the content is moved to stay inside the free part of the view. */
  shift: { x: number; y: number };
}

/** Space kept between a note and the edges of the free part of the view, in pixels. */
const NOTE_MARGIN = 10;
/** How far the pointer may move in a click, in pixels; further is a drag. */
export const CLICK_TOLERANCE = 4;

/** Pixels kept between names written in the scene that were moved apart. */
const LABEL_GAP = 1;

/** The direction that is up on screen for a camera looking back along `toward`. */
function screenUp(toward: Vector3, up: Vector3): Vector3 {
  const forward = toward.clone().normalize().negate();
  const right = new Vector3().crossVectors(forward, up).normalize();
  return new Vector3().crossVectors(right, forward);
}

export interface HologramOptions {
  container: HTMLElement;
}

/**
 * The renderer, camera and controls shared by every view. It draws a frame only when
 * something changed, and stops drawing while the canvas is hidden.
 */
export class Hologram {
  readonly scene = new Scene();
  readonly camera = new PerspectiveCamera(38, 1, 0.05, 500);
  readonly renderer: WebGLRenderer;
  readonly labels = new CSS2DRenderer();
  readonly controls: OrbitControls;
  readonly pixelRatio: number;

  private readonly container: HTMLElement;
  private readonly raycaster = new Raycaster();
  private readonly resizeObserver: ResizeObserver;
  private readonly visibility: IntersectionObserver;
  private readonly timer = new Timer();
  private readonly grid: GridHelper;
  private animationFrame = 0;
  private hasPlaced = false;
  private dirty = true;
  private visible = true;
  private disposed = false;
  /** The last framed box, refit on resize until the user moves the camera. */
  private framed: { box: Box3; view: Required<FitView> } | null = null;
  private insets: Insets = NO_INSETS;
  /** Pixels across the top of the free area kept for notes; zero when they need none. */
  private noteBand = 0;
  private flight: {
    fromPosition: Vector3;
    toPosition: Vector3;
    fromTarget: Vector3;
    toTarget: Vector3;
    elapsed: number;
    duration: number;
  } | null = null;
  /** Called before each frame; each returns true to keep animating. */
  private readonly frameCallbacks = new Set<(delta: number) => boolean>();
  /** Notes written into the scene, which stay above the labels whatever their depth. */
  private readonly anchors = new Set<PlacedAnchor>();
  /** How far each name in the scene is moved to be readable, in pixels. */
  private readonly labelShifts = new WeakMap<HTMLElement, { x: number; y: number }>();

  constructor({ container }: HologramOptions) {
    this.container = container;
    this.pixelRatio = Math.min(window.devicePixelRatio, 2);
    this.renderer = new WebGLRenderer({ antialias: true, powerPreference: 'default' });
    this.renderer.setPixelRatio(this.pixelRatio);
    this.renderer.setClearColor(new Color(BACKGROUND), 1);
    this.renderer.domElement.style.display = 'block';
    container.appendChild(this.renderer.domElement);

    const labelElement = this.labels.domElement;
    labelElement.style.position = 'absolute';
    labelElement.style.inset = '0';
    labelElement.style.pointerEvents = 'none';
    container.appendChild(labelElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.rotateSpeed = 0.6;
    this.controls.addEventListener('change', () => this.requestRender());
    this.letGoWhenMoved(this.renderer.domElement);

    this.grid = new GridHelper(80, 64, PALETTE.grid, PALETTE.grid);
    // Fog fades the far grid into the background instead of letting it blur into a haze.
    // Only the grid and lines use fog; the model's own materials ignore it.
    this.scene.fog = new Fog(BACKGROUND, 20, 60);
    const gridMaterials = Array.isArray(this.grid.material)
      ? this.grid.material
      : [this.grid.material];
    for (const material of gridMaterials) {
      material.transparent = true;
      material.opacity = 0.12;
      material.depthWrite = false;
    }
    this.scene.add(this.grid);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.visibility = new IntersectionObserver(([entry]) => {
      this.visible = entry?.isIntersecting ?? true;
      if (this.visible) this.requestRender();
    });
    this.visibility.observe(container);
    this.resize();
    this.loop();
  }

  requestRender(): void {
    this.dirty = true;
  }

  /**
   * Stops framing the model once the camera is moved by hand. A click, as to select a
   * layer, leaves the framing alone, so the model still follows the size of the view.
   */
  private letGoWhenMoved(canvas: HTMLElement): void {
    const letGo = () => {
      this.flight = null;
      this.framed = null;
    };
    let pressed = { x: 0, y: 0 };
    canvas.addEventListener('pointerdown', (event) => {
      pressed = { x: event.clientX, y: event.clientY };
    });
    canvas.addEventListener('pointermove', (event) => {
      const moved = Math.hypot(event.clientX - pressed.x, event.clientY - pressed.y);
      if (event.buttons && moved > CLICK_TOLERANCE) letGo();
    });
    canvas.addEventListener('wheel', letGo, { passive: true });
  }

  /** Runs `callback` before every frame until it is removed; true keeps frames coming. */
  animate(callback: (delta: number) => boolean): () => void {
    this.frameCallbacks.add(callback);
    this.requestRender();
    return () => this.frameCallbacks.delete(callback);
  }

  /**
   * HTML that stays beside a point in the scene as the camera moves. `center` is the
   * point of the element that sits on the scene point, from (0, 0) at its top left to
   * (1, 1) at its bottom right; by default its bottom middle, so it stands above.
   */
  anchor(center: { x: number; y: number } = { x: 0.5, y: 1 }): SceneAnchor {
    const element = document.createElement('div');
    element.className = 'trainloss-viz-anchor';
    // The content moves on its own when the point is near an edge, so the note stays whole.
    const content = document.createElement('div');
    element.appendChild(content);
    const placed: PlacedAnchor = { outer: element, content, shift: { x: 0, y: 0 } };
    const resized = new ResizeObserver(() => {
      this.requestRender();
      this.notesResized();
    });
    resized.observe(content);
    const object = new CSS2DObject(element);
    object.center.set(center.x, center.y);
    this.scene.add(object);
    this.anchors.add(placed);
    const target = new Vector3();
    let gliding = false;
    const stop = this.animate((delta) => {
      if (!gliding) return false;
      const step = 1 - Math.exp(-delta * 9);
      object.position.lerp(target, step);
      if (object.position.distanceTo(target) < 1e-3) {
        object.position.copy(target);
        gliding = false;
      }
      return true;
    });
    return {
      element: content,
      moveTo: (position, animate = true) => {
        target.copy(position);
        if (!animate || !object.visible) {
          object.position.copy(position);
          gliding = false;
        } else gliding = true;
        this.requestRender();
      },
      setVisible: (visible) => {
        object.visible = visible;
        this.requestRender();
      },
      dispose: () => {
        stop();
        resized.disconnect();
        this.anchors.delete(placed);
        element.remove();
        object.removeFromParent();
      },
    };
  }

  /** Where the camera is and looks, to restore after the scene is rebuilt. */
  get view(): { position: Vector3; target: Vector3 } {
    return { position: this.camera.position.clone(), target: this.controls.target.clone() };
  }

  /** Whether the camera has been placed by a fit yet. */
  get placed(): boolean {
    return this.hasPlaced;
  }

  /** Whether the camera still frames what it was last fit to: the user has not moved it since. */
  get framing(): boolean {
    return this.framed !== null;
  }

  private resize(): void {
    const { clientWidth: width, clientHeight: height } = this.container;
    if (width === 0 || height === 0) return;
    this.camera.aspect = width / height;
    this.applyViewOffset(width, height);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    this.renderer.domElement.style.width = `${width}px`;
    this.renderer.domElement.style.height = `${height}px`;
    this.labels.setSize(width, height);
    this.fitNotes(width);
    if (this.framed) this.fit(this.framed.box, false, this.framed.view);
    this.requestRender();
  }

  /**
   * Keeps the model clear of panels drawn over the canvas: the view centers in the
   * uncovered area, and fitting sizes the model to it.
   */
  setInsets(insets: Insets): void {
    const same =
      insets.top === this.insets.top &&
      insets.right === this.insets.right &&
      insets.bottom === this.insets.bottom &&
      insets.left === this.insets.left;
    if (same) return;
    this.insets = { ...insets };
    const { clientWidth: width, clientHeight: height } = this.container;
    if (width === 0 || height === 0) return;
    this.fitNotes(width);
    this.applyViewOffset(width, height);
    this.camera.updateProjectionMatrix();
    if (this.framed) this.fit(this.framed.box, true, this.framed.view);
    this.requestRender();
  }

  /** Tells notes how wide they can be, as `--note-room`, and still fit beside panels. */
  private fitNotes(width: number): void {
    const room = width - this.insets.left - this.insets.right - 2 * NOTE_MARGIN;
    this.labels.domElement.style.setProperty('--note-room', `${Math.max(80, room)}px`);
  }

  private applyViewOffset(width: number, height: number): void {
    const { top, right, bottom, left } = this.insets;
    if (!top && !right && !bottom && !left) {
      this.camera.clearViewOffset();
      return;
    }
    // Shifting the rendered window moves the point the camera looks at to the middle of
    // the free area.
    this.camera.setViewOffset(width, height, (right - left) / 2, (bottom - top) / 2, width, height);
  }

  /** The field of view and aspect of the area panels leave free, less `reserved` at the top. */
  private freeView(reserved = 0): { fov: number; aspect: number } {
    const { clientWidth: width, clientHeight: height } = this.container;
    const { top, right, bottom, left } = this.insets;
    const freeWidth = Math.max(80, width - left - right);
    const freeHeight = Math.max(80, height - top - bottom - reserved);
    if (!width || !height || (freeWidth === width && freeHeight === height)) {
      return { fov: this.camera.fov, aspect: this.camera.aspect };
    }
    const tan = Math.tan(MathUtils.degToRad(this.camera.fov) / 2) * (freeHeight / height);
    return { fov: MathUtils.radToDeg(2 * Math.atan(tan)), aspect: freeWidth / freeHeight };
  }

  /** Places the floor grid just below the given content. */
  setFloor(y: number): void {
    this.grid.position.y = y;
    this.requestRender();
  }

  /** Moves the camera so the box fills the view. */
  fit(box: Box3, animate = true, view: FitView = {}): void {
    const resolved: Required<FitView> = {
      direction: (view.direction ?? VIEW_DIRECTION).clone().normalize(),
      margin: view.margin ?? 1.04,
      roomForNotes: view.roomForNotes ?? false,
    };
    this.framed = { box: box.clone(), view: resolved };
    this.noteBand = resolved.roomForNotes ? this.notesHeight() : 0;
    const center = box.getCenter(new Vector3());
    const free = this.freeView(this.noteBand);
    const distance =
      resolved.margin * fitDistance(box, resolved.direction, this.camera.up, free.fov, free.aspect);
    if (this.scene.fog instanceof Fog) {
      this.scene.fog.near = distance * 0.7;
      this.scene.fog.far = distance * 1.7;
    }
    // The camera looks half the band above the middle of the box, which puts the box in
    // the middle of the area under the band.
    const target = center.clone();
    const height = this.container.clientHeight;
    if (this.noteBand && height) {
      const perPixel = (2 * distance * Math.tan(MathUtils.degToRad(this.camera.fov) / 2)) / height;
      target.addScaledVector(
        screenUp(resolved.direction, this.camera.up),
        (this.noteBand / 2) * perPixel,
      );
    }
    this.flyTo(target.clone().addScaledVector(resolved.direction, distance), target, animate);
  }

  /** The height the shown notes need at the top of the view, with space around them. */
  private notesHeight(): number {
    let height = 0;
    for (const anchor of this.anchors) height = Math.max(height, anchor.content.offsetHeight);
    return height ? height + 2 * NOTE_MARGIN : 0;
  }

  /**
   * A note appeared, went or changed size: the band follows it, and a model framed with
   * room for notes is framed again under the new band.
   */
  private notesResized(): void {
    const roomForNotes = this.framed?.view.roomForNotes ?? false;
    if (!roomForNotes && !this.noteBand) return;
    const height = this.notesHeight();
    if (Math.abs(height - this.noteBand) < 2) return;
    if (this.framed && roomForNotes) this.fit(this.framed.box, true, this.framed.view);
    else this.noteBand = height;
  }

  /** Places the floor grid under an object without moving the camera. */
  setFloorUnder(object: Object3D, gap = 1.2): void {
    object.updateMatrixWorld(true);
    const box = new Box3().setFromObject(object);
    if (!box.isEmpty()) this.setFloor(box.min.y - gap);
  }

  /** Fits the camera to an object's bounds and returns the bottom of those bounds. */
  fitObject(object: Object3D, animate = true, view: FitView = {}): number {
    object.updateMatrixWorld(true);
    const box = new Box3().setFromObject(object);
    this.fit(box, animate, view);
    return box.min.y;
  }

  /** Fits the camera to an object together with another box, such as a row of tokens. */
  fitWith(object: Object3D, extra: Box3, animate = true): void {
    object.updateMatrixWorld(true);
    const box = new Box3().setFromObject(object);
    if (!extra.isEmpty()) box.union(extra);
    this.fit(box, animate);
  }

  /** Flies to a point and looks at it from a fixed three-quarter angle. */
  focusOn(point: Vector3, distance: number): void {
    this.framed = null;
    this.flyTo(point.clone().addScaledVector(VIEW_DIRECTION, distance), point.clone());
  }

  flyTo(position: Vector3, target: Vector3, animate = true): void {
    this.hasPlaced = true;
    if (!animate) {
      this.camera.position.copy(position);
      this.controls.target.copy(target);
      this.controls.update();
      this.requestRender();
      return;
    }
    this.flight = {
      fromPosition: this.camera.position.clone(),
      toPosition: position,
      fromTarget: this.controls.target.clone(),
      toTarget: target,
      elapsed: 0,
      duration: 0.7,
    };
    this.requestRender();
  }

  /** Returns the nearest hit among `objects` under a point in client coordinates. */
  pick(clientX: number, clientY: number, objects: Object3D[]): Intersection | null {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const pointer = new Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    this.raycaster.params.Points = { threshold: 0.06 };
    this.raycaster.params.Line = { threshold: 0.05 };
    this.raycaster.setFromCamera(pointer, this.camera);
    return this.raycaster.intersectObjects(objects, false)[0] ?? null;
  }

  private loop = (): void => {
    if (this.disposed) return;
    this.animationFrame = requestAnimationFrame(this.loop);
    const delta = Math.min(this.timer.update().getDelta(), 0.1);
    if (!this.visible) return;

    let animating = this.controls.update(delta);
    if (this.flight) {
      const flight = this.flight;
      flight.elapsed += delta;
      const t = Math.min(1, flight.elapsed / flight.duration);
      const eased = 1 - Math.pow(1 - t, 3);
      this.camera.position.lerpVectors(flight.fromPosition, flight.toPosition, eased);
      this.controls.target.lerpVectors(flight.fromTarget, flight.toTarget, eased);
      this.camera.lookAt(this.controls.target);
      if (t >= 1) this.flight = null;
      animating = true;
    }
    for (const callback of this.frameCallbacks) if (callback(delta)) animating = true;
    if (!animating && !this.dirty) return;
    this.dirty = false;

    this.renderer.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
    this.spreadLabels();
    // The label renderer stacks its elements by depth; notes go on top of them all.
    for (const anchor of this.anchors) {
      anchor.outer.style.zIndex = '100000';
      this.keepInside(anchor);
    }
  };

  /**
   * Moves names written in the scene sideways where the edge of the free view would cut them,
   * and down where they would cover names placed before them, such as the tokens of a text
   * seen from the side. Names are placed from the top down, so a column of them keeps its
   * order, and layers' names after the rest; a layer's name moves at most its own height, and
   * one that would still cover another is hidden, since the layer list names it.
   */
  private spreadLabels(): void {
    const items: {
      element: HTMLElement;
      layerName: boolean;
      left: number;
      right: number;
      top: number;
      height: number;
      x: number;
    }[] = [];
    const view = this.container.getBoundingClientRect();
    const low = view.left + this.insets.left + LABEL_GAP;
    const high = view.right - this.insets.right - LABEL_GAP;
    for (const child of this.labels.domElement.children) {
      const element = child as HTMLElement;
      if (element.classList.contains('trainloss-viz-anchor')) continue;
      const { display, opacity } = element.style;
      if (display === 'none' || (opacity !== '' && Number(opacity) < 0.05)) continue;
      const rect = element.getBoundingClientRect();
      if (!rect.width || !rect.height) continue;
      const shift = this.labelShifts.get(element) ?? { x: 0, y: 0 };
      const left = rect.left - shift.x;
      // A name goes out of the view together with what it names.
      const inView = left + rect.width / 2 > low && left + rect.width / 2 < high;
      const x = inView
        ? Math.round(Math.max(low - left, 0) + Math.min(high - left - rect.width, 0))
        : 0;
      items.push({
        element,
        layerName: element.classList.contains('trainloss-viz-layer'),
        left: left + x,
        right: left + x + rect.width,
        top: rect.top - shift.y,
        height: rect.height,
        x,
      });
    }
    items.sort((a, b) => Number(a.layerName) - Number(b.layerName) || a.top - b.top);
    const placed: { left: number; right: number; top: number; bottom: number }[] = [];
    for (const { element, layerName, left, right, top: start, height, x } of items) {
      let top = start;
      let hidden = false;
      for (;;) {
        const below = top;
        const cover = placed.find(
          (other) =>
            other.left < right &&
            left < other.right &&
            other.top < below + height &&
            below < other.bottom,
        );
        if (!cover) break;
        top = cover.bottom + LABEL_GAP;
        if (layerName && top - start > height) {
          hidden = true;
          break;
        }
      }
      const y = hidden ? 0 : Math.round(top - start);
      const last = this.labelShifts.get(element);
      if (x !== (last?.x ?? 0) || y !== (last?.y ?? 0)) {
        element.style.translate = x || y ? `${x}px ${y}px` : '';
        this.labelShifts.set(element, { x, y });
      }
      element.style.visibility = hidden ? 'hidden' : '';
      if (!hidden) placed.push({ left, right, top, bottom: top + height });
    }
  }

  /**
   * Moves a note's content so all of it is inside the part of the view text leaves free,
   * and inside the band kept for notes when there is one.
   */
  private keepInside(anchor: PlacedAnchor): void {
    const rect = anchor.content.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const box = this.container.getBoundingClientRect();
    const { top, right, bottom, left } = this.insets;
    const lowest = this.noteBand
      ? box.top + top + this.noteBand - NOTE_MARGIN
      : box.bottom - bottom - NOTE_MARGIN;
    const fit = (start: number, size: number, low: number, high: number) => {
      if (size > high - low || start < low) return low - start;
      if (start + size > high) return high - (start + size);
      return 0;
    };
    // Where the content would be without the last shift.
    const x = rect.left - anchor.shift.x;
    const y = rect.top - anchor.shift.y;
    const shift = {
      x: Math.round(
        fit(x, rect.width, box.left + left + NOTE_MARGIN, box.right - right - NOTE_MARGIN),
      ),
      y: Math.round(fit(y, rect.height, box.top + top + NOTE_MARGIN, lowest)),
    };
    if (shift.x === anchor.shift.x && shift.y === anchor.shift.y) return;
    anchor.shift = shift;
    anchor.content.style.translate = `${shift.x}px ${shift.y}px`;
  }

  dispose(): void {
    this.disposed = true;
    this.frameCallbacks.clear();
    cancelAnimationFrame(this.animationFrame);
    this.resizeObserver.disconnect();
    this.visibility.disconnect();
    this.controls.dispose();
    this.timer.dispose();
    this.grid.geometry.dispose();
    const gridMaterials = Array.isArray(this.grid.material)
      ? this.grid.material
      : [this.grid.material];
    for (const material of gridMaterials) material.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.renderer.domElement.remove();
    this.labels.domElement.remove();
  }
}
