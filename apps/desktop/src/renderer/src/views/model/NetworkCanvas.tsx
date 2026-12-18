import {
  Hologram,
  NetworkModel,
  sameNetworkTarget,
  type Insets,
  type NetworkLayout,
  type NetworkTarget,
} from '@trainloss/viz';
import { Crosshair, Maximize } from 'lucide-react';
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { IconButton } from '../../ui/IconButton';
import styles from './ArchitectureCanvas.module.css';
import { InsetsContext, ModeSwitch, type ModeOption, type ViewMode } from './CanvasOverlay';
import type { NetworkPaint } from './network/paint';
import { hasWebGL2 } from './webgl';
import './viz-labels.css';

const CLICK_TOLERANCE = 4;
const NO_PAINT: NetworkPaint[] = [];

interface Props {
  layout: NetworkLayout;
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
  /** Panels drawn over the view, such as a pass's controls. */
  children?: ReactNode;
}

/** The 3D view of a layered network: convolutional, recurrent or read from a checkpoint. */
export function NetworkCanvas({
  layout,
  selected,
  onSelect,
  nameOf,
  modes,
  mode = 'architecture',
  onModeChange,
  active = null,
  paint = NO_PAINT,
  legend,
  children,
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
  // During a pass the camera follows the step, unless the reader turns that off.
  const [follow, setFollow] = useState(true);
  const passView = mode === 'pass';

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

  useEffect(() => {
    const scene = hologram.current;
    if (!scene) return;
    const built = new NetworkModel(layout, {
      pixelRatio: scene.pixelRatio,
      onLabel: (layer) => select.current({ layer, part: null }),
    });
    scene.scene.add(built.group);
    model.current = built;
    painted.current.clear();
    const bottom = scene.fitObject(built.group, false);
    scene.setFloor(bottom - 1.2);
    return () => {
      built.dispose();
      model.current = null;
    };
  }, [layout]);

  useEffect(() => {
    model.current?.setEmphasis(hover?.target ?? null, selected);
    hologram.current?.requestRender();
  }, [hover, selected, layout]);

  useEffect(() => {
    model.current?.setActive(active);
    hologram.current?.requestRender();
  }, [active, layout]);

  const activeLayer = active?.layer ?? null;
  useEffect(() => {
    const scene = hologram.current;
    const current = model.current;
    if (!scene || !current) return;
    if (passView && follow && activeLayer !== null) {
      // The step in the middle, with the layers on either side for context.
      const box = current.layersBox(activeLayer - 1, activeLayer + 1);
      if (!box.isEmpty()) scene.fit(box);
    }
  }, [passView, follow, activeLayer, layout]);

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

  const setInsets = useCallback((insets: Insets | null) => {
    hologram.current?.setInsets(insets ?? { top: 0, right: 0, bottom: 0, left: 0 });
  }, []);

  const pickAt = (clientX: number, clientY: number): NetworkTarget | null => {
    const scene = hologram.current;
    const current = model.current;
    if (!scene || !current) return null;
    const hit = scene.pick(clientX, clientY, current.targets);
    return hit ? current.targetFor(hit) : null;
  };

  return (
    <div className={styles.canvas} data-mode={mode}>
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
      <div className={styles.toolbar}>
        {passView && !noWebGL ? (
          <IconButton
            label={follow ? 'Stop following the pass' : 'Follow the pass with the camera'}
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
              if (scene && current) scene.fitObject(current.group);
            }}
          >
            <Maximize size={13} strokeWidth={1.8} />
          </IconButton>
        )}
      </div>
      {legend && !noWebGL ? <div className={styles.legend}>{legend}</div> : null}
    </div>
  );
}
