import {
  Hologram,
  NetworkModel,
  sameNetworkTarget,
  type NetworkBuild,
  type Insets,
  type MapPoint,
  type NetworkFocus,
  type NetworkLayout,
  type NetworkTarget,
  type SceneAnchor,
} from '@trainloss/viz';
import { Crosshair, Maximize } from 'lucide-react';
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { IconButton } from '../../ui/IconButton';
import styles from './ArchitectureCanvas.module.css';
import { InsetsContext, ModeSwitch, type ModeOption, type ViewMode } from './CanvasOverlay';
import { Replaced } from './leaving';
import type { NetworkPaint } from './network/paint';
import { hasWebGL2 } from './webgl';
import './viz-labels.css';

const CLICK_TOLERANCE = 4;
/** In a pass the note about the step stands in a band kept clear above the network. */
const NOTE_ROOM = { roomForNotes: true };
const NO_PAINT: NetworkPaint[] = [];

interface Props {
  layout: NetworkLayout;
  /** A name for each layer, so an edit can tell which layers it added. */
  layerKeys?: readonly string[];
  selected: NetworkTarget | null;
  onSelect(target: NetworkTarget | null): void;
  /** The name shown while the pointer is over a layer or part. */
  nameOf(target: NetworkTarget): string;
  /** The view switcher; left out, the view has one mode. */
  modes?: ModeOption[];
  mode?: ViewMode;
  onModeChange?(mode: ViewMode): void;
  /** The layer a pass is at: it lights up, and the layers after it wait in the dark. */
  active?: NetworkTarget | null;
  /** Maps and values to draw on layers, such as a pass's outputs or the weights. */
  paint?: NetworkPaint[];
  /** A note in the corner, such as what the colors mean. */
  legend?: ReactNode;
  /** Written in the scene above the layer the pass is at, and moving with it. */
  note?: ReactNode;
  /** Panels drawn over the view, such as a pass's controls. */
  children?: ReactNode;
  /** During a pass, the part zoomed into: it is shown alone and the camera flies to it. */
  focus?: NetworkFocus | null;
  /** During a pass, a click: the layer under the pointer, and the map value if it hit one. */
  onPick?(target: NetworkTarget | null, point: MapPoint | null): void;
}

/** The 3D view of a layered network: convolutional, recurrent or read from a checkpoint. */
export function NetworkCanvas({
  layout,
  layerKeys,
  selected,
  onSelect,
  nameOf,
  modes,
  mode = 'architecture',
  onModeChange,
  active = null,
  paint = NO_PAINT,
  legend,
  note = null,
  children,
  focus = null,
  onPick,
}: Props) {
  const host = useRef<HTMLDivElement>(null);
  const hologram = useRef<Hologram | null>(null);
  const model = useRef<NetworkModel | null>(null);
  /** What each layer shows now, by `layer:part`, so only changes are drawn. */
  const painted = useRef(new Map<string, string>());
  const pointerDown = useRef<{ x: number; y: number } | null>(null);
  const select = useRef(onSelect);
  useEffect(() => {
    select.current = onSelect;
  }, [onSelect]);
  const [hover, setHover] = useState<{ target: NetworkTarget; x: number; y: number } | null>(null);
  const [noWebGL] = useState(() => !hasWebGL2());
  // A pass shows the whole network from the side; following moves in on each step instead.
  const [follow, setFollow] = useState(false);
  const passView = mode === 'pass';
  const shownFocus = passView ? focus : null;
  const keepKey = shownFocus ? JSON.stringify(shownFocus.keep) : '';
  const litKey = shownFocus ? JSON.stringify(shownFocus.lit) : '';

  useEffect(() => {
    if (!host.current || noWebGL) return;
    let instance: Hologram;
    try {
      instance = new Hologram({ container: host.current });
    } catch (error) {
      console.error('The 3D view could not start', error);
      return;
    }
    hologram.current = instance;
    return () => {
      instance.dispose();
      hologram.current = null;
    };
  }, [noWebGL]);

  // An edit rebuilds the network where it was: what it added grows in and what it removed
  // shrinks away, while the camera frames the new network, unless it was moved by hand.
  const keys = useRef(layerKeys);
  useEffect(() => {
    keys.current = layerKeys;
  }, [layerKeys]);
  const inPassView = useRef(mode === 'pass');
  useEffect(() => {
    inPassView.current = mode === 'pass';
  }, [mode]);
  const built = useRef<NetworkBuild | null>(null);
  const [replaced] = useState(() => new Replaced<NetworkModel>());
  useEffect(() => () => replaced.clear(), [replaced]);
  useEffect(() => {
    const scene = hologram.current;
    if (!scene) return;
    const next = new NetworkModel(layout, {
      pixelRatio: scene.pixelRatio,
      onLabel: (layer) => select.current({ layer, part: null }),
    });
    scene.scene.add(next.group);
    model.current = next;
    painted.current.clear();
    const names = keys.current ?? layout.centers.map((_, layer) => String(layer));
    const earlier = built.current;
    const build = { layout, keys: names };
    built.current = build;
    const previous = replaced.take();
    if (earlier && scene.placed) {
      scene.setFloorUnder(next.group);
      next.growFrom(earlier, names);
      if (previous) replaced.retire(scene, previous, previous.leaveFor(build, earlier.keys));
      if (scene.framing) {
        if (inPassView.current) scene.fit(next.bounds(), true, NOTE_ROOM);
        else scene.fitObject(next.group);
      }
    } else {
      previous?.dispose();
      const bottom = scene.fitObject(next.group, false);
      scene.setFloor(bottom - 1.2);
    }
    const stopGrowing = scene.animate((delta) => next.update(delta));
    return () => {
      stopGrowing();
      // The next build animates out what the edit removed from it.
      replaced.hold(next);
      model.current = null;
    };
  }, [layout, replaced]);

  useEffect(() => {
    model.current?.setEmphasis(hover?.target ?? null, selected);
    hologram.current?.requestRender();
  }, [hover, selected, layout]);

  useEffect(() => {
    model.current?.setActive(active);
    hologram.current?.requestRender();
  }, [active, layout]);

  const activeLayer = active?.layer ?? null;
  const framedPart = useRef(false);
  const followed = useRef(follow);
  const inPass = useRef(passView);
  useEffect(() => {
    const scene = hologram.current;
    const current = model.current;
    const enteredPass = passView && !inPass.current;
    inPass.current = passView;
    if (!scene || !current) return;
    const stoppedFollowing = followed.current && !follow;
    followed.current = follow;
    // Zoomed into a part, the camera flies in to it whether or not it follows the pass.
    if (shownFocus) {
      framedPart.current = true;
      const box = current.focusBox(shownFocus.keep);
      if (!box.isEmpty()) scene.fit(box, true, NOTE_ROOM);
      return;
    }
    const leftPart = framedPart.current;
    framedPart.current = false;
    if (!passView) return;
    if (follow && activeLayer !== null) {
      // The step in the middle, with the layers on either side for context.
      const box = current.layersBox(activeLayer - 1, activeLayer + 1);
      if (!box.isEmpty()) scene.fit(box, true, NOTE_ROOM);
      return;
    }
    // Into the pass, back out of a part, or no longer following: the whole network.
    if (enteredPass || leftPart || stoppedFollowing) scene.fit(current.bounds(), true, NOTE_ROOM);
    // The network is read when the step changes, not when an edit rebuilds it; the focus
    // by its key.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [passView, follow, activeLayer, keepKey]);

  // The part shown alone, and what its step lights.
  useEffect(() => {
    model.current?.setFocus(shownFocus);
    hologram.current?.requestRender();
    // The keys stand for the focus.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [keepKey, litKey, layout]);

  // The note about the step stands above the layer the pass is at and glides along.
  const [anchor, setAnchor] = useState<SceneAnchor | null>(null);
  useEffect(() => {
    const scene = hologram.current;
    if (!scene) return;
    const created = scene.anchor();
    setAnchor(created);
    return () => {
      created.dispose();
      setAnchor(null);
    };
  }, [noWebGL]);
  const showNote = passView && Boolean(note);
  const placed = useRef(false);
  useEffect(() => {
    const current = model.current;
    if (!anchor || !current) return;
    anchor.setVisible(showNote);
    if (!showNote) {
      placed.current = false;
      return;
    }
    // Zoomed in, the note stands above the part looked at.
    const shownLayer = shownFocus?.keep[shownFocus.keep.length - 1]?.layer ?? activeLayer ?? 0;
    anchor.moveTo(current.layerTop(shownLayer), placed.current);
    placed.current = true;
    // The focus is read by its key.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [anchor, showNote, activeLayer, layout, keepKey]);

  // Leaving the pass, the whole model comes back into view.
  useEffect(() => {
    const scene = hologram.current;
    const current = model.current;
    if (!passView && scene && current) scene.fitObject(current.group);
  }, [passView]);

  useEffect(() => {
    const current = model.current;
    if (!current) return;
    const wanted = new Map(paint.map((entry) => [`${entry.layer}:${entry.part ?? ''}`, entry]));
    for (const [slot, key] of painted.current) {
      if (wanted.get(slot)?.key === key) continue;
      const [layer, part] = slot.split(':');
      current.clearMaps(Number(layer), part ? Number(part) : null);
      painted.current.delete(slot);
    }
    for (const [slot, entry] of wanted) {
      if (painted.current.get(slot) === entry.key) continue;
      if (entry.maps) current.setMaps(entry.layer, entry.part, entry.maps);
      if (entry.units)
        current.setUnits(entry.layer, entry.part, entry.units.values, entry.units.scale);
      painted.current.set(slot, entry.key);
    }
    hologram.current?.requestRender();
  }, [paint, layout]);

  // Text over the view reports the edges it covers: the camera frames the model in the
  // rest, and notes in the scene keep out from under it.
  const root = useRef<HTMLDivElement>(null);
  const setInsets = useCallback((insets: Insets | null) => {
    const edges = insets ?? { top: 0, right: 0, bottom: 0, left: 0 };
    hologram.current?.setInsets(edges);
    const element = root.current;
    if (element) {
      for (const side of ['top', 'right', 'bottom', 'left'] as const) {
        element.dataset[`inset${side[0]!.toUpperCase()}${side.slice(1)}`] = String(edges[side]);
        element.style.setProperty(`--inset-${side}`, `${edges[side]}px`);
      }
    }
  }, []);

  const pickAt = (clientX: number, clientY: number): NetworkTarget | null => {
    const scene = hologram.current;
    const current = model.current;
    if (!scene || !current) return null;
    const hit = scene.pick(clientX, clientY, current.targets);
    return hit ? current.targetFor(hit) : null;
  };

  return (
    <div ref={root} className={styles.canvas} data-mode={mode} data-scene-canvas>
      {noWebGL ? (
        <p className={styles.unavailable} role="alert">
          The 3D view needs WebGL 2, which this computer does not provide.
        </p>
      ) : null}
      <div
        ref={host}
        className={styles.host}
        onPointerDown={(event) => {
          pointerDown.current = { x: event.clientX, y: event.clientY };
        }}
        onPointerMove={(event) => {
          if (event.buttons !== 0) return;
          const target = pickAt(event.clientX, event.clientY);
          const rect = event.currentTarget.getBoundingClientRect();
          setHover((previous) => {
            if (!target) return null;
            const x = event.clientX - rect.left;
            const y = event.clientY - rect.top;
            if (previous && sameNetworkTarget(previous.target, target))
              return { ...previous, x, y };
            return { target, x, y };
          });
        }}
        onPointerLeave={() => setHover(null)}
        onClick={(event) => {
          const start = pointerDown.current;
          if (
            start &&
            Math.hypot(event.clientX - start.x, event.clientY - start.y) > CLICK_TOLERANCE
          ) {
            return;
          }
          if (passView && onPick) {
            const scene = hologram.current;
            const current = model.current;
            const mapHit =
              scene && current
                ? scene.pick(event.clientX, event.clientY, current.mapTargets)
                : null;
            const point = mapHit && current ? current.mapPointFor(mapHit) : null;
            onPick(pickAt(event.clientX, event.clientY), point);
            return;
          }
          onSelect(pickAt(event.clientX, event.clientY));
        }}
      />
      {hover ? (
        <div className={styles.tooltip} style={{ left: hover.x + 14, top: hover.y + 14 }}>
          {nameOf(hover.target)}
        </div>
      ) : null}
      {modes && onModeChange ? (
        <ModeSwitch modes={modes} mode={mode} onMode={onModeChange} />
      ) : null}
      <InsetsContext.Provider value={setInsets}>{children}</InsetsContext.Provider>
      {anchor && showNote ? createPortal(note, anchor.element) : null}
      <div className={styles.toolbar}>
        {passView && !noWebGL ? (
          <IconButton
            label="Follow the pass"
            size="sm"
            active={follow}
            aria-pressed={follow}
            onClick={() => setFollow((value) => !value)}
          >
            <Crosshair size={13} strokeWidth={1.8} />
          </IconButton>
        ) : null}
        {noWebGL ? null : (
          <IconButton
            label="Fit to view"
            size="sm"
            onClick={() => {
              setFollow(false);
              const scene = hologram.current;
              const current = model.current;
              if (!scene || !current) return;
              const box = shownFocus ? current.focusBox(shownFocus.keep) : null;
              if (box && !box.isEmpty()) scene.fit(box, true, NOTE_ROOM);
              else if (passView) scene.fit(current.bounds(), true, NOTE_ROOM);
              else scene.fitObject(current.group);
            }}
          >
            <Maximize size={13} strokeWidth={1.8} />
          </IconButton>
        )}
      </div>
      {legend && !noWebGL ? (
        <div className={styles.legend} data-keep-clear>
          {legend}
        </div>
      ) : null}
    </div>
  );
}
