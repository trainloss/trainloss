import type { ArchitectureSpec } from '@trainloss/models';
import { ArchitectureModel, Hologram, sameTarget, type ElementTarget } from '@trainloss/viz';
import { Maximize, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { IconButton } from '../../ui/IconButton';
import styles from './ArchitectureCanvas.module.css';
import { targetName } from './describe';
import './viz-labels.css';

interface Props {
  spec: ArchitectureSpec;
  selected: ElementTarget | null;
  onSelect(target: ElementTarget | null): void;
}

const CLICK_TOLERANCE = 4;

export function ArchitectureCanvas({ spec, selected, onSelect }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const hologram = useRef<Hologram | null>(null);
  const model = useRef<ArchitectureModel | null>(null);
  const pointerDown = useRef<{ x: number; y: number } | null>(null);
  const [hover, setHover] = useState<{ target: ElementTarget; x: number; y: number } | null>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);

  useEffect(() => {
    if (!host.current) return;
    const instance = new Hologram({ container: host.current });
    hologram.current = instance;
    return () => {
      instance.dispose();
      hologram.current = null;
    };
  }, []);

  const fitAll = (animate = true) => {
    const scene = hologram.current;
    const current = model.current;
    if (!scene || !current) return;
    scene.fitObject(current.group, animate);
  };

  const focus = (layer: number) => {
    const scene = hologram.current;
    const current = model.current;
    if (!scene || !current) return;
    setFocusLayer(layer);
    scene.focusOn(current.layerCenter(layer), 9);
  };

  useEffect(() => {
    const scene = hologram.current;
    if (!scene) return;
    const built = new ArchitectureModel(spec, {
      pixelRatio: scene.pixelRatio,
      onLayerLabel: (layer) => focus(layer),
    });
    scene.scene.add(built.group);
    model.current = built;
    const bottom = scene.fitObject(built.group, false);
    scene.setFloor(bottom - 1.2);
    setFocusLayer(null);
    return () => {
      built.dispose();
      model.current = null;
    };
  }, [spec]);

  useEffect(() => {
    model.current?.setEmphasis(hover?.target ?? null, selected, focusLayer);
    hologram.current?.requestRender();
  }, [hover, selected, focusLayer]);

  const pickAt = (clientX: number, clientY: number): ElementTarget | null => {
    const scene = hologram.current;
    const current = model.current;
    if (!scene || !current) return null;
    const hit = scene.pick(clientX, clientY, current.targets);
    return hit ? current.targetFor(hit) : null;
  };

  return (
    <div className={styles.canvas}>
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
            if (previous && sameTarget(previous.target, target)) return { ...previous, x, y };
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
          const target = pickAt(event.clientX, event.clientY);
          onSelect(target);
          if (target?.layer !== null && target?.layer !== undefined) setFocusLayer(target.layer);
        }}
      />
      {hover ? (
        <div className={styles.tooltip} style={{ left: hover.x + 14, top: hover.y + 14 }}>
          {targetName(hover.target, spec)}
        </div>
      ) : null}
      <div className={styles.toolbar}>
        {focusLayer !== null ? (
          <span className={styles.focus}>
            Layer {focusLayer}
            <IconButton
              label="Show all layers"
              size="sm"
              onClick={() => {
                setFocusLayer(null);
                onSelect(null);
                fitAll();
              }}
            >
              <X size={12} strokeWidth={2} />
            </IconButton>
          </span>
        ) : null}
        <IconButton label="Fit to view" size="sm" onClick={() => fitAll()}>
          <Maximize size={13} strokeWidth={1.8} />
        </IconButton>
      </div>
    </div>
  );
}
