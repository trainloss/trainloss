import type { ArchitectureSpec } from '@trainloss/models';
import { ArchitectureModel, Hologram, sameTarget, type ElementTarget } from '@trainloss/viz';
import { Maximize, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage } from '../../lib/bridge';
import { EngineError } from '../../state/engine';
import { IconButton } from '../../ui/IconButton';
import styles from './ArchitectureCanvas.module.css';
import { targetName } from './describe';
import { loadLayerWeights, type LayerWeights } from './weights';
import './viz-labels.css';

export type ViewMode = 'architecture' | 'weights';

export type WeightStatus =
  | { state: 'idle' }
  | { state: 'loading'; loaded: number; total: number }
  | { state: 'done'; loaded: number; total: number }
  | { state: 'error'; message: string; missingPackage: string | null };

interface Props {
  spec: ArchitectureSpec;
  info: ModelInfo | null;
  mode: ViewMode;
  weightStatus: WeightStatus;
  selected: ElementTarget | null;
  onSelect(target: ElementTarget | null): void;
  onModeChange(mode: ViewMode): void;
  onWeightStatus(status: WeightStatus): void;
}

const CLICK_TOLERANCE = 4;
const MODES: { id: ViewMode; label: string }[] = [
  { id: 'architecture', label: 'Architecture' },
  { id: 'weights', label: 'Weights' },
];

export function ArchitectureCanvas({
  spec,
  info,
  mode,
  weightStatus,
  selected,
  onSelect,
  onModeChange,
  onWeightStatus,
}: Props) {
  const host = useRef<HTMLDivElement>(null);
  const hologram = useRef<Hologram | null>(null);
  const model = useRef<ArchitectureModel | null>(null);
  const pointerDown = useRef<{ x: number; y: number } | null>(null);
  const weightCache = useRef(new Map<number, LayerWeights>());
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
    weightCache.current.clear();
  }, [spec, info]);

  // Local models load every layer; Hub models load the focused layer, since each layer
  // is a download.
  useEffect(() => {
    const current = model.current;
    const scene = hologram.current;
    if (!current || !scene) return;
    if (mode !== 'weights' || !info) {
      current.clearWeights();
      scene.requestRender();
      onWeightStatus({ state: 'idle' });
      return;
    }
    let cancelled = false;
    const cache = weightCache.current;
    const layers = info.path
      ? Array.from({ length: spec.layers }, (_, layer) => layer)
      : [focusLayer ?? 0];
    const apply = (layer: number, weights: LayerWeights) => {
      current.setHeadWeights(layer, weights.query, weights.kv);
      current.setNeuronValues(layer, weights.neurons);
      scene.requestRender();
    };
    for (const [layer, weights] of cache) apply(layer, weights);

    void (async () => {
      const pending = layers.filter((layer) => !cache.has(layer));
      let loaded = cache.size;
      const total = info.path ? spec.layers : loaded + pending.length;
      for (const layer of pending) {
        if (cancelled) return;
        onWeightStatus({ state: 'loading', loaded, total });
        try {
          const weights = await loadLayerWeights(spec, info, layer, current.neuronsPerLayer);
          if (cancelled) return;
          cache.set(layer, weights);
          apply(layer, weights);
          loaded += 1;
        } catch (error) {
          if (cancelled) return;
          onWeightStatus({
            state: 'error',
            message: errorMessage(error),
            missingPackage:
              error instanceof EngineError && error.missingDependency ? 'numpy' : null,
          });
          return;
        }
      }
      onWeightStatus({ state: 'done', loaded, total });
    })();
    return () => {
      cancelled = true;
    };
  }, [mode, info, spec, focusLayer, onWeightStatus]);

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
      <div className={styles.modes} role="tablist" aria-label="View">
        {MODES.map(({ id, label }) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={mode === id}
            className={styles.mode}
            disabled={id === 'weights' && !info?.tensors.length}
            onClick={() => onModeChange(id)}
          >
            {label}
          </button>
        ))}
      </div>
      <div className={styles.toolbar}>
        {weightStatus.state === 'loading' ? (
          <span className={styles.progress}>
            {weightStatus.loaded} of {weightStatus.total} layers read
          </span>
        ) : null}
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
      {mode === 'weights' ? (
        <div className={styles.legend} aria-label="Brightness scale">
          <span>Weight norm</span>
          <span className={styles.ramp} />
          <span className={styles.rampLabels}>
            <span>Low</span>
            <span>High</span>
          </span>
        </div>
      ) : null}
    </div>
  );
}
