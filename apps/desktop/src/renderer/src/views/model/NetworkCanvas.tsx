import {
  Hologram,
  NetworkModel,
  sameNetworkTarget,
  type NetworkLayout,
  type NetworkTarget,
} from '@trainloss/viz';
import { Maximize } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { IconButton } from '../../ui/IconButton';
import styles from './ArchitectureCanvas.module.css';
import { hasWebGL2 } from './webgl';
import './viz-labels.css';

const CLICK_TOLERANCE = 4;

interface Props {
  layout: NetworkLayout;
  selected: NetworkTarget | null;
  onSelect(target: NetworkTarget | null): void;
  /** The name shown while the pointer is over a layer or part. */
  nameOf(target: NetworkTarget): string;
}

/** The 3D view of a layered network: convolutional, recurrent or read from a checkpoint. */
export function NetworkCanvas({ layout, selected, onSelect, nameOf }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const hologram = useRef<Hologram | null>(null);
  const model = useRef<NetworkModel | null>(null);
  const pointerDown = useRef<{ x: number; y: number } | null>(null);
  const select = useRef(onSelect);
  useEffect(() => {
    select.current = onSelect;
  }, [onSelect]);
  const [hover, setHover] = useState<{ target: NetworkTarget; x: number; y: number } | null>(null);
  const [noWebGL] = useState(() => !hasWebGL2());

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

  const pickAt = (clientX: number, clientY: number): NetworkTarget | null => {
    const scene = hologram.current;
    const current = model.current;
    if (!scene || !current) return null;
    const hit = scene.pick(clientX, clientY, current.targets);
    return hit ? current.targetFor(hit) : null;
  };

  return (
    <div className={styles.canvas}>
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
      <div className={styles.toolbar}>
        {noWebGL ? null : (
          <IconButton
            label="Fit to view"
            size="sm"
            onClick={() => {
              const scene = hologram.current;
              const current = model.current;
              if (scene && current) scene.fitObject(current.group);
            }}
          >
            <Maximize size={13} strokeWidth={1.8} />
          </IconButton>
        )}
      </div>
    </div>
  );
}
