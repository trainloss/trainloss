import type { ArchitectureSpec } from '@trainloss/models';
import {
  CLICK_TOLERANCE,
  ArchitectureModel,
  Hologram,
  MAX_TOKEN_TILES,
  sameTarget,
  SIDE_VIEW,
  TokenStream,
  type ElementTarget,
  type Insets,
  type PartFocus,
  type SceneAnchor,
  type TokenTile,
} from '@trainloss/viz';
import { Crosshair, Maximize, X } from 'lucide-react';
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { weightFiles } from '@shared/model-files';
import type { ModelInfo } from '@shared/models';
import { errorMessage } from '../../lib/bridge';
import { missingPackagesOf } from '../../state/engine';
import { IconButton } from '../../ui/IconButton';
import styles from './ArchitectureCanvas.module.css';
import { InsetsContext, ModeSwitch, type ViewMode } from './CanvasOverlay';
import { Replaced } from './leaving';
import { targetName } from './describe';
import type { InferenceView } from './useInference';
import { hasWebGL2 } from './webgl';
import { loadLayerWeights, weightsOnDisk, type LayerWeights } from './weights';
import './viz-labels.css';

export type { ViewMode } from './CanvasOverlay';

export type WeightStatus =
  | { state: 'idle' }
  | { state: 'loading'; loaded: number; total: number }
  | { state: 'done'; loaded: number; total: number }
  | { state: 'error'; message: string; missingPackages: string[] };

interface Props {
  spec: ArchitectureSpec;
  info: ModelInfo | null;
  /** True when the settings are edited: the checkpoint's weights no longer fit. */
  edited?: boolean;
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
  /**
   * Where a pass is, which lights that part and fades what it has not reached: -2 for the
   * tokens, -1 for the embeddings, a layer, or the layer count for the output.
   */
  progress?: number | null;
  /** Written in the scene above the stage the pass is at, and moving with it. */
  note?: ReactNode;
  /**
   * A part of the model shown alone during a pass: the rest fades away and the camera
   * flies in to it.
   */
  focus?: PartFocus | null;
  /** A click on the model during a pass, with the drawn MLP unit it hit, if any. */
  onPick?(target: ElementTarget | null, point: number | null): void;
  /** Panels drawn over the view, such as a pass's controls. */
  children?: ReactNode;
}
/** A pass is seen from the side, under a band kept clear for the note about the step. */
const PASS_VIEW = { direction: SIDE_VIEW, roomForNotes: true };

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

export function ArchitectureCanvas({
  spec,
  info,
  edited = false,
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
  progress = null,
  note = null,
  focus = null,
  onPick,
  children,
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
  // A pass shows the whole model from the side; following moves in on each step instead.
  const [follow, setFollow] = useState(false);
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

  /** The whole model and the tokens it reads, from the side, under the band for notes. */
  const fitPass = () => {
    const scene = hologram.current;
    const stream = tokenStream.current;
    const current = model.current;
    if (!scene || !stream || !current) return;
    const box = current.bounds();
    if (!stream.bounds.isEmpty()) box.union(stream.bounds);
    scene.fit(box, true, PASS_VIEW);
  };

  const focusOnLayer = (layer: number) => {
    const scene = hologram.current;
    const current = model.current;
    if (!scene || !current) return;
    setFocusLayer(layer);
    scene.focusOn(current.layerCenter(layer), 9);
  };

  // An edit rebuilds the model where it was: what it added grows in and what it removed
  // shrinks away, while the camera frames the new model, unless it was moved by hand.
  const shownMode = useRef(mode);
  useEffect(() => {
    shownMode.current = mode;
  }, [mode]);
  const builtSpec = useRef<ArchitectureSpec | null>(null);
  const [replaced] = useState(() => new Replaced<ArchitectureModel>());
  useEffect(() => () => replaced.clear(), [replaced]);
  useEffect(() => {
    const scene = hologram.current;
    if (!scene) return;
    const built = new ArchitectureModel(spec, {
      pixelRatio: scene.pixelRatio,
      onLayerLabel: (layer) => focusOnLayer(layer),
    });
    scene.scene.add(built.group);
    model.current = built;
    const earlier = builtSpec.current;
    builtSpec.current = spec;
    const previous = replaced.take();
    const reframe = Boolean(earlier && scene.placed && scene.framing);
    if (earlier && scene.placed) {
      scene.setFloorUnder(built.group);
      built.growFrom(earlier);
      if (previous) replaced.retire(scene, previous, previous.leaveFor(spec));
    } else {
      previous?.dispose();
      const bottom = scene.fitObject(built.group, false);
      scene.setFloor(bottom - 1.2);
    }
    const stopGrowing = scene.animate((delta) => built.update(delta));
    setFocusLayer((layer) => (layer !== null && layer < spec.layers ? layer : null));
    const stream = new TokenStream(spec, {
      pixelRatio: scene.pixelRatio,
      onSelect: (index) => selectToken.current(index),
    });
    scene.scene.add(stream.group);
    tokenStream.current = stream;
    // The tokenizer view frames the tokens, which an edit does not move.
    if (reframe && shownMode.current === 'pass') {
      const box = built.bounds();
      if (!stream.bounds.isEmpty()) box.union(stream.bounds);
      scene.fit(box, true, PASS_VIEW);
    } else if (reframe && shownMode.current !== 'tokenizer') scene.fitObject(built.group);
    return () => {
      stopGrowing();
      // The next build animates out what the edit removed from it.
      replaced.hold(built);
      stream.dispose();
      model.current = null;
      tokenStream.current = null;
    };
  }, [spec, replaced]);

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

  // The tokenizer view looks at the input end of the model, where tokens enter. A pass
  // shows the tokens there too, in front of the whole model. The camera moves only when
  // the view changes, so Architecture and Weights share a view.
  const tokenView = mode === 'tokenizer';
  const passView = mode === 'pass';
  const shownFocus = passView ? focus : null;
  const focused = shownFocus !== null;
  // The parts kept on screen, and the ones lit, as keys: the camera moves when the kept
  // part changes, the note when the lit one does.
  const keepKey = shownFocus ? JSON.stringify(shownFocus.keep) : '';
  const litKey = shownFocus ? JSON.stringify(shownFocus.lit) : '';
  useEffect(() => {
    const stream = tokenStream.current;
    const current = model.current;
    if (!stream || !current) return;
    stream.group.visible = tokenView || (passView && !focused);
    current.showInputOnly(tokenView);
    hologram.current?.requestRender();
  }, [tokenView, passView, focused, spec]);
  useEffect(() => {
    const scene = hologram.current;
    const stream = tokenStream.current;
    const current = model.current;
    if (!scene || !stream || !current) return;
    if (tokenView) scene.fit(stream.bounds, true, stream.view);
    else if (passView) fitPass();
    else scene.fitObject(current.group);
    // A change of view moves the camera here; an edit, where the model is built.
  }, [tokenView, passView]);

  // Following a pass: the tokens until it runs, then each part of the model as the pass
  // reaches it, with two stages on either side for context, still from the side. Not
  // following, the whole model stays in view and the step lights up in it.
  // The space the tokens take up, as a key: another text may need more of it.
  const [tokenSpace, setTokenSpace] = useState('');
  const framedTokens = useRef(tokenSpace);
  const framedPart = useRef(false);
  const followed = useRef(follow);
  useEffect(() => {
    const scene = hologram.current;
    const stream = tokenStream.current;
    const current = model.current;
    if (!scene || !stream || !current || !passView) return;
    const stoppedFollowing = followed.current && !follow;
    followed.current = follow;
    const otherTokens = framedTokens.current !== tokenSpace;
    framedTokens.current = tokenSpace;
    // Zoomed into a part, the camera flies in to it whether or not it follows the pass.
    if (shownFocus) {
      framedPart.current = true;
      const box = current.focusBox(shownFocus.keep);
      if (!box.isEmpty()) scene.fit(box, true, PASS_VIEW);
      return;
    }
    const leftPart = framedPart.current;
    framedPart.current = false;
    if (!follow) {
      // A view the user moved stays where it is when another text runs.
      if (leftPart || stoppedFollowing || (otherTokens && scene.framing)) fitPass();
      return;
    }
    if (progress === null || progress <= -2) {
      scene.fit(current.stagesBox(-1, 1).union(stream.bounds), true, PASS_VIEW);
    } else scene.fit(current.stagesBox(progress - 2, progress + 2), true, PASS_VIEW);
    // The model is read when the step changes, not when an edit rebuilds it; the focus
    // by its key.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [passView, follow, progress, tokenSpace, keepKey]);

  // The part shown alone, and what its step lights.
  useEffect(() => {
    model.current?.setFocus(shownFocus);
    hologram.current?.requestRender();
    // The keys stand for the focus.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [keepKey, litKey, spec]);

  useEffect(() => {
    const stream = tokenStream.current;
    const scene = hologram.current;
    if (!stream || !scene) return;
    const rows = stream.rows;
    stream.setTokens(tokens ?? []);
    // Reframe when the text grows or shrinks by a row of tiles.
    if (mode === 'tokenizer' && stream.rows !== rows) {
      scene.fit(stream.bounds, true, stream.view);
    } else if (mode === 'pass') {
      setTokenSpace(JSON.stringify(stream.bounds));
    }
    scene.requestRender();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tokens, spec]);

  // The note about the step stands above the part of the model the pass is at, or above
  // the tokens before a run, and glides along as the pass moves.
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
  const showNote = mode === 'pass' && Boolean(note);
  const placed = useRef(false);
  useEffect(() => {
    const current = model.current;
    const stream = tokenStream.current;
    if (!anchor || !current || !stream) return;
    anchor.setVisible(showNote);
    if (!showNote) {
      placed.current = false;
      return;
    }
    // Zoomed into a part, the note stands over what the step lights, but above all of the
    // part, so it never covers the rest of it.
    const zoomedTop = () => {
      const above = current.focusTop(shownFocus!.keep);
      if (!shownFocus!.lit.length) return above;
      const lit = current.focusTop(shownFocus!.lit);
      return above.setX(lit.x).setZ(lit.z).setY(Math.max(above.y, lit.y));
    };
    const point = shownFocus
      ? zoomedTop()
      : progress === null || progress <= -2
        ? stream.top
        : current.stageTop(progress);
    anchor.moveTo(point, placed.current);
    placed.current = true;
    // The keys stand for the focus.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [anchor, showNote, progress, spec, tokenSpace, keepKey, litKey]);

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

  // Models on disk load every layer, as do Hub models already in the Hugging Face cache;
  // other Hub models load the focused layer, since each layer is a download.
  useEffect(() => {
    const current = model.current;
    const scene = hologram.current;
    if (!current || !scene) return;
    if (mode !== 'weights' || !info || edited) {
      current.clearWeights();
      scene.requestRender();
      onWeightStatus({ state: 'idle' });
      return;
    }
    let cancelled = false;
    const cache = weightCache.current;
    const onDisk = weightsOnDisk(info);
    const layers = onDisk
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
      const total = onDisk ? spec.layers : loaded + pending.length;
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
  }, [mode, info, edited, spec, focusLayer, onWeightStatus, weightAttempt]);

  // A trace colors heads by the chosen statistic, lights each layer by how far it moved
  // the residual stream, and notes what the lens predicts along the way.
  useEffect(() => {
    const current = model.current;
    if (!current) return;
    // A pass writes what the lens predicts along the way; the parts keep their own colors.
    const shown = mode === 'pass' ? inference : null;
    current.setHeadLevels(null);
    current.setLayerLevels(null);
    current.setLayerNotes(shown?.notes ?? null);
    hologram.current?.requestRender();
  }, [mode, inference, spec]);

  useEffect(() => {
    if (mode === 'tokenizer') model.current?.setEmphasis(null, null, null);
    else if (mode === 'pass')
      model.current?.setEmphasis(hover?.target ?? null, selected, null, focused ? null : progress);
    else model.current?.setEmphasis(hover?.target ?? null, selected, focusLayer);
    hologram.current?.requestRender();
  }, [hover, selected, focusLayer, mode, progress, spec, focused]);

  const hitAt = (clientX: number, clientY: number) => {
    const scene = hologram.current;
    const current = model.current;
    if (!scene || !current) return null;
    return scene.pick(clientX, clientY, current.targets);
  };
  const pickAt = (clientX: number, clientY: number): ElementTarget | null => {
    const hit = hitAt(clientX, clientY);
    return hit ? (model.current?.targetFor(hit) ?? null) : null;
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
          const hit = hitAt(event.clientX, event.clientY);
          const target = hit ? (model.current?.targetFor(hit) ?? null) : null;
          if (mode === 'pass' && onPick) {
            onPick(target, hit ? (model.current?.pointFor(hit) ?? null) : null);
            return;
          }
          onSelect(target);
          if (target?.layer !== null && target?.layer !== undefined) setFocusLayer(target.layer);
        }}
      />
      {hover ? (
        <div className={styles.tooltip} style={{ left: hover.x + 14, top: hover.y + 14 }}>
          {targetName(hover.target, spec)}
        </div>
      ) : null}
      <ModeSwitch
        mode={mode}
        onMode={onModeChange}
        modes={[
          { id: 'architecture', label: 'Architecture' },
          {
            id: 'weights',
            label: 'Weights',
            unavailable: !info?.tensors.length
              ? weightFiles(info?.files ?? [])
                ? 'Needs safetensors weights'
                : 'No weights in this model'
              : edited
                ? 'Reset the architecture to see the weights'
                : null,
          },
          {
            id: 'tokenizer',
            label: 'Tokenizer',
            unavailable: info?.hasTokenizer ? null : 'No tokenizer in this model',
          },
          {
            id: 'pass',
            label: 'Pass',
            unavailable:
              info && weightFiles(info.files) && info.hasTokenizer
                ? null
                : 'Needs the weights and the tokenizer',
          },
        ]}
      />
      <InsetsContext.Provider value={setInsets}>{children}</InsetsContext.Provider>
      {anchor && showNote ? createPortal(note, anchor.element) : null}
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
        {focusLayer !== null && mode !== 'tokenizer' && mode !== 'pass' ? (
          <span className={styles.focus}>
            Layer {focusLayer + 1}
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
              if (shownFocus && scene && current) {
                const box = current.focusBox(shownFocus.keep);
                if (!box.isEmpty()) scene.fit(box, true, PASS_VIEW);
              } else if (passView) fitPass();
              else fitAll();
            }}
          >
            <Maximize size={13} strokeWidth={1.8} />
          </IconButton>
        )}
      </div>
      {mode === 'weights' && !noWebGL ? (
        <div className={styles.legend} aria-label="Color scales" data-keep-clear>
          <Ramp label="Head weight norm" tone="head" low="Low" high="High" />
          <Ramp label="MLP unit weight norm" tone="mlp" low="Low" high="High" />
        </div>
      ) : null}
    </div>
  );
}
