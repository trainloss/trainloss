import type { ArchitectureSpec } from '@trainloss/models';
import {
  ArchitectureModel,
  Hologram,
  MAX_TOKEN_TILES,
  sameTarget,
  TokenStream,
  type ElementTarget,
  type TokenTile,
} from '@trainloss/viz';
import { Maximize, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage } from '../../lib/bridge';
import { missingPackagesOf } from '../../state/engine';
import { IconButton } from '../../ui/IconButton';
import styles from './ArchitectureCanvas.module.css';
import { targetName } from './describe';
import { HEAD_METRICS } from './inference';
import type { InferenceView } from './useInference';
import { loadLayerWeights, type LayerWeights } from './weights';
import './viz-labels.css';

export type ViewMode = 'architecture' | 'weights' | 'tokenizer' | 'inference';

export type WeightStatus =
  | { state: 'idle' }
  | { state: 'loading'; loaded: number; total: number }
  | { state: 'done'; loaded: number; total: number }
  | { state: 'error'; message: string; missingPackages: string[] };

interface Props {
  spec: ArchitectureSpec;
  info: ModelInfo | null;
  mode: ViewMode;
  weightStatus: WeightStatus;
  selected: ElementTarget | null;
  onSelect(target: ElementTarget | null): void;
  onModeChange(mode: ViewMode): void;
  onWeightStatus(status: WeightStatus): void;
  /** Changing it reads the weights again, after installing a missing package. */
  weightAttempt: number;
  tokens: TokenTile[] | null;
  selectedToken: number | null;
  tokenVector: Float32Array | null;
  onSelectToken(index: number | null): void;
  inference: InferenceView | null;
}

const CLICK_TOLERANCE = 4;
const MODES: { id: ViewMode; label: string }[] = [
  { id: 'architecture', label: 'Architecture' },
  { id: 'weights', label: 'Weights' },
  { id: 'tokenizer', label: 'Tokenizer' },
  { id: 'inference', label: 'Inference' },
];

function Ramp({
  label,
  tone,
  low,
  high,
}: {
  label: string;
  tone: 'head' | 'mlp';
  low: string;
  high: string;
}) {
  return (
    <div className={styles.rampRow}>
      <span>{label}</span>
      <span className={styles.ramp} data-tone={tone} />
      <span className={styles.rampLabels}>
        <span>{low}</span>
        <span>{high}</span>
      </span>
    </div>
  );
}

let webGL2: boolean | null = null;

/**
 * Whether this window can create a WebGL 2 context. Some virtual machines, remote sessions
 * and old graphics drivers cannot, and three.js throws when it tries.
 */
function hasWebGL2(): boolean {
  if (webGL2 === null) {
    const context = document.createElement('canvas').getContext('webgl2');
    webGL2 = context !== null;
    context?.getExtension('WEBGL_lose_context')?.loseContext();
  }
  return webGL2;
}

export function ArchitectureCanvas({
  spec,
  info,
  mode,
  weightStatus,
  selected,
  onSelect,
  onModeChange,
  onWeightStatus,
  weightAttempt,
  tokens,
  selectedToken,
  tokenVector,
  onSelectToken,
  inference,
}: Props) {
  const host = useRef<HTMLDivElement>(null);
  const hologram = useRef<Hologram | null>(null);
  const model = useRef<ArchitectureModel | null>(null);
  const pointerDown = useRef<{ x: number; y: number } | null>(null);
  const weightCache = useRef(new Map<number, LayerWeights>());
  const tokenStream = useRef<TokenStream | null>(null);
  const selectToken = useRef(onSelectToken);
  useEffect(() => {
    selectToken.current = onSelectToken;
  }, [onSelectToken]);
  const [hover, setHover] = useState<{ target: ElementTarget; x: number; y: number } | null>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [noWebGL] = useState(() => !hasWebGL2());

  useEffect(() => {
    if (!host.current || noWebGL) return;
    let instance: Hologram;
    try {
      instance = new Hologram({ container: host.current });
    } catch (error) {
      // Leave the view empty rather than take down the window.
      console.error('The 3D view could not start', error);
      return;
    }
    hologram.current = instance;
    return () => {
      instance.dispose();
      hologram.current = null;
    };
  }, [noWebGL]);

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
    const stream = new TokenStream(spec, {
      pixelRatio: scene.pixelRatio,
      onSelect: (index) => selectToken.current(index),
    });
    scene.scene.add(stream.group);
    tokenStream.current = stream;
    return () => {
      built.dispose();
      stream.dispose();
      model.current = null;
      tokenStream.current = null;
    };
  }, [spec]);

  // The tokenizer view looks at the input end of the model, where tokens enter. The camera
  // moves only when entering or leaving it, so Architecture and Weights share a view.
  const tokenView = mode === 'tokenizer';
  useEffect(() => {
    const scene = hologram.current;
    const stream = tokenStream.current;
    const current = model.current;
    if (!scene || !stream || !current) return;
    stream.group.visible = tokenView;
    current.showInputOnly(tokenView);
    if (tokenView) scene.fit(stream.bounds, true, stream.view);
    else scene.fitObject(current.group);
  }, [tokenView, spec]);

  useEffect(() => {
    const stream = tokenStream.current;
    const scene = hologram.current;
    if (!stream || !scene) return;
    const rows = stream.rows;
    stream.setTokens(tokens ?? []);
    // Reframe when the text grows or shrinks by a row of tiles.
    if (mode === 'tokenizer' && stream.rows !== rows) {
      scene.fit(stream.bounds, true, stream.view);
    }
    scene.requestRender();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tokens, spec]);

  useEffect(() => {
    tokenStream.current?.setSelected(selectedToken);
    hologram.current?.requestRender();
  }, [selectedToken, tokens, spec]);

  useEffect(() => {
    tokenStream.current?.setVector(mode === 'tokenizer' ? tokenVector : null);
    hologram.current?.requestRender();
  }, [tokenVector, mode, spec]);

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
            missingPackages: missingPackagesOf(error),
          });
          return;
        }
      }
      onWeightStatus({ state: 'done', loaded, total });
    })();
    return () => {
      cancelled = true;
    };
  }, [mode, info, spec, focusLayer, onWeightStatus, weightAttempt]);

  // A trace colors heads by the chosen statistic, lights each layer by how far it moved
  // the residual stream, and notes what the lens predicts along the way.
  useEffect(() => {
    const current = model.current;
    if (!current) return;
    const shown = mode === 'inference' ? inference : null;
    current.setHeadLevels(shown?.headLevels ?? null);
    current.setLayerLevels(shown?.layerLevels ?? null);
    current.setLayerNotes(shown?.notes ?? null);
    hologram.current?.requestRender();
  }, [mode, inference, spec]);

  useEffect(() => {
    if (mode === 'tokenizer') model.current?.setEmphasis(null, null, null);
    else model.current?.setEmphasis(hover?.target ?? null, selected, focusLayer);
    hologram.current?.requestRender();
  }, [hover, selected, focusLayer, mode]);

  const pickAt = (clientX: number, clientY: number): ElementTarget | null => {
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
          if (event.buttons !== 0 || mode === 'tokenizer') return;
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
          if (mode === 'tokenizer') {
            const stream = tokenStream.current;
            const hit =
              stream && hologram.current?.pick(event.clientX, event.clientY, stream.targets);
            onSelectToken(hit ? stream.tokenFor(hit) : null);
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
            disabled={
              (id === 'weights' && !info?.tensors.length) ||
              (id === 'tokenizer' && !info?.hasTokenizer) ||
              (id === 'inference' && !(info?.tensors.length && info.hasTokenizer))
            }
            onClick={() => onModeChange(id)}
          >
            {label}
          </button>
        ))}
      </div>
      <div className={styles.toolbar}>
        {mode === 'tokenizer' && tokens && tokens.length > MAX_TOKEN_TILES ? (
          <span className={styles.progress}>
            First {MAX_TOKEN_TILES} of {tokens.length.toLocaleString('en-US')} tokens
          </span>
        ) : null}
        {weightStatus.state === 'loading' ? (
          <span className={styles.progress}>
            {weightStatus.loaded} of {weightStatus.total} layers read
          </span>
        ) : null}
        {focusLayer !== null && mode !== 'tokenizer' ? (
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
        {noWebGL ? null : (
          <IconButton label="Fit to view" size="sm" onClick={() => fitAll()}>
            <Maximize size={13} strokeWidth={1.8} />
          </IconButton>
        )}
      </div>
      {mode === 'weights' && !noWebGL ? (
        <div className={styles.legend} aria-label="Color scales">
          <Ramp label="Head weight norm" tone="head" low="Low" high="High" />
          <Ramp label="MLP unit weight norm" tone="mlp" low="Low" high="High" />
        </div>
      ) : null}
      {mode === 'inference' && inference && !noWebGL ? (
        <div className={styles.legend} aria-label="Color scale">
          <Ramp
            label={HEAD_METRICS.find((entry) => entry.id === inference.metric)?.scale ?? ''}
            tone="head"
            low="0"
            high={inference.metric === 'spread' ? '1' : '100%'}
          />
        </div>
      ) : null}
    </div>
  );
}
