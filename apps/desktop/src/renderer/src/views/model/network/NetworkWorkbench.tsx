import {
  analyzeNetwork,
  demoFor,
  describeAblations,
  describeChanges,
  fitAblations,
  fitTrainedTensors,
  networkParameters,
  NetworkWeights,
  NO_ABLATIONS,
  planPass,
  sameLayer,
  type Ablations,
  type NetworkAnalysis,
  type NetworkSpec,
  type PassInput,
} from '@trainloss/models';
import { sequenceLayout, type NetworkTarget } from '@trainloss/viz';
import { RotateCcw } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { useModelEdits } from '../../../state/model-edits';
import { rememberedMode, rememberMode, type ViewMode } from '../CanvasOverlay';
import { onModeRequest } from '../../../state/model-mode';
import { useTabState } from '../../../state/tab-memory';
import type { DetailRow } from '../describe';
import { Rows } from '../InspectorParts';
import canvas from '../ArchitectureCanvas.module.css';
import inspector from '../ModelEditor.module.css';
import { NetworkCanvas } from '../NetworkCanvas';
import { Parameters } from '../NetworkEditor';
import { layerCountRows, networkLayerRows, networkTargetName } from '../network-describe';
import { PapersSection } from '../PapersView';
import { SidePanel } from '../SidePanel';
import { count } from '../../../lib/format';
import { NetworkExport } from './CodeView';
import { LayerSettings, silenceable } from './EditView';
import { firstValue, inputShape, valueKey, type InputValue } from './input';
import { stepPaint, weightPaint, type NetworkPaint } from './paint';
import { NetworkPassNote } from './PassNote';
import { NetworkPassOverlay, useNetworkPlayer, usePreparedInput } from './PassView';
import { useShippedWeights } from './shipped-weights';
import { usePass, type PassRun } from './usePass';
import { LayerWeights } from './WeightsView';

/** A network the workbench can show: built in, or read from a notebook. */
export interface WorkbenchModel {
  /** The editor source; edits are kept under it. */
  source: string;
  /** Picks the demo input, the shipped weights, the papers and file names. */
  id: string;
  name: string;
  /** The published design, before any edits. */
  spec: NetworkSpec;
  facts: DetailRow[];
  about: DetailRow[];
  note: string | null;
  papers: boolean;
}

const UNTRAINED =
  'Untrained. Each weight is a fixed value drawn the way PyTorch initializes that layer, seeded by the tensor’s name, so every pass gives the same numbers.';

const NO_PAINT: NetworkPaint[] = [];

/** The color key for the weights drawn on the network; filters only where there are any. */
function WeightsLegend({ filters }: { filters: boolean }) {
  return (
    <div className={canvas.rampRow}>
      <span>{filters ? 'Filter weights and unit weight sizes' : 'Unit weight sizes'}</span>
      <span className={canvas.ramp} data-tone="diverging" />
      <span className={canvas.rampLabels}>
        <span>Below 0</span>
        <span>0</span>
        <span>Above 0</span>
      </span>
    </div>
  );
}

/**
 * A network in 3D, with its structure, its weights, or an input passing through it step
 * by step; and beside it, the model's details, its settings to edit and its code.
 */
export function NetworkWorkbench({ model }: { model: WorkbenchModel }) {
  const edits = useModelEdits((state) => state.bySource[model.source]);
  const update = useModelEdits((state) => state.update);
  const reset = useModelEdits((state) => state.reset);
  const [mode, setMode] = useState<ViewMode>(() => rememberedMode(model.source));
  useEffect(() => onModeRequest(model.source, setMode), [model.source]);
  const [selected, setSelected] = useTabState<NetworkTarget | null>('selected', null);

  const { spec, analysis } = useMemo(() => {
    const edited = edits?.spec;
    if (edited) {
      try {
        return { spec: edited, analysis: analyzeNetwork(edited) };
      } catch {
        // A saved edit that no longer fits falls back to the published design.
      }
    }
    return { spec: model.spec, analysis: analyzeNetwork(model.spec) };
  }, [edits?.spec, model.spec]);

  const layout = useMemo(() => sequenceLayout(analysis), [analysis]);
  const layerKeys = useMemo(() => spec.layers.map((layer) => layer.name), [spec]);
  const plan = useMemo(() => planPass(spec), [spec]);
  const ablations = useMemo(
    () => fitAblations(edits?.ablations ?? NO_ABLATIONS, new Set(plan.map((step) => step.id))),
    [edits?.ablations, plan],
  );
  const demo = useMemo(() => demoFor(model.id, spec), [model.id, spec]);
  const shipped = useShippedWeights(demo.weights);

  // The pass runs once the pass view is opened.
  const [passWanted, setPassWanted] = useState(() => mode === 'pass');

  // An input made for one input shape is dropped when an edit changes the shape.
  const shapeKey = JSON.stringify(inputShape(spec));
  const fallback = useMemo(() => firstValue(demo, spec), [demo, shapeKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const [chosen, setChosen] = useTabState<{ shape: string; value: InputValue } | null>(
    'pass.input',
    null,
  );
  const value = chosen && chosen.shape === shapeKey ? chosen.value : fallback;
  const prepared = usePreparedInput(demo, spec, value);

  // Shipped weights fitted to the network as edited: a resized layer keeps its trained
  // weights, and what an edit added copies trained units with their outputs unread.
  const parameters = useMemo(() => networkParameters(spec, analysis), [spec, analysis]);
  const fitted = useMemo(() => {
    if (!shipped) return null;
    const trained = new Map(
      [...shipped.tensors].map(([key, values]) => [
        key,
        { shape: shipped.shapes.get(key) ?? [values.length], values },
      ]),
    );
    return fitTrainedTensors(trained, parameters);
  }, [shipped, parameters]);

  const runKey = `${JSON.stringify(spec)}|${JSON.stringify(ablations)}|${valueKey(value)}|${shipped ? 'trained' : ''}`;
  const run = useMemo((): PassRun | null => {
    if (!passWanted || !prepared.result || (demo.weights && !shipped)) return null;
    return {
      input: prepared.result.input,
      spec,
      ablations,
      trained: fitted?.tensors ?? new Map(),
      key: runKey,
    };
  }, [passWanted, prepared, demo.weights, shipped, fitted, spec, ablations, runKey]);
  const pass = usePass(run);
  const onValue = useMemo(
    () => (next: InputValue) => setChosen({ shape: shapeKey, value: next }),
    [shapeKey, setChosen],
  );
  const weights = useMemo(() => {
    return new NetworkWeights(parameters, fitted?.tensors ?? new Map(), null, fitted?.carried);
  }, [parameters, fitted]);
  const player = useNetworkPlayer({
    spec,
    analysis,
    weights,
    demo,
    pass,
    value,
    onValue,
    active: mode === 'pass',
  });

  const changes = useMemo(() => describeChanges(model.spec, spec), [model.spec, spec]);
  const headSteps = useMemo(
    () =>
      new Set(
        plan
          .filter((step) => spec.layers[step.layer]!.kind === 'transformer')
          .map((step) => step.id),
      ),
    [plan, spec],
  );
  const ablationLines = useMemo(
    () => describeAblations(ablations, headSteps),
    [ablations, headSteps],
  );

  const loadingWeights = Boolean(demo.weights) && !shipped;
  const resized = Boolean(fitted?.carried.size);
  const added =
    changes.length > 0 &&
    weights.parameters.some((tensor) => weights.origin(tensor.key) === 'seeded');
  const weightsNote = loadingWeights
    ? 'Loading the trained weights.'
    : shipped
      ? `${shipped.note}${resized ? ' Layers you resized keep their trained weights: added maps and units copy trained ones, and the weights that read them start at zero.' : ''}${added ? ' Layers you added start untrained.' : ''}`
      : UNTRAINED;

  const toggleUnit = (stepId: string, unit: number) => {
    const current = ablations.silenced[stepId] ?? [];
    const next = current.includes(unit)
      ? current.filter((entry) => entry !== unit)
      : [...current, unit].sort((a, b) => a - b);
    const silenced = { ...ablations.silenced };
    if (next.length) silenced[stepId] = next;
    else delete silenced[stepId];
    update(model.source, { ablations: { ...ablations, silenced } });
  };

  const canSilence = (stepId: string) => {
    const planned = plan.find((entry) => entry.id === stepId);
    return Boolean(
      planned && silenceable(spec, planned) && !analysis.layers[planned.layer]!.sequence,
    );
  };

  // What the 3D view draws: each step's output up to where the pass is, or the weights.
  const step = player.step;
  const passPaint = useMemo((): NetworkPaint[] => {
    if (mode !== 'pass') return NO_PAINT;
    const paints = new Map<string, NetworkPaint>();
    for (let at = 0; at <= player.modelIndex; at += 1) {
      const done = pass.steps[at];
      if (!done) break;
      const paint = stepPaint(done, runKey);
      paints.set(`${paint.layer}:${paint.part ?? ''}`, paint);
    }
    return [...paints.values()];
  }, [mode, player.modelIndex, pass.steps, runKey]);
  // Weights change with the design and with the shipped weights, not with the input.
  const weightsKey = `${JSON.stringify(spec)}|${shipped ? 'shipped' : ''}`;
  const weightsPaint = useMemo(
    () => (mode === 'weights' ? weightPaint(weights, weightsKey) : NO_PAINT),
    [mode, weights, weightsKey],
  );
  const active = mode === 'pass' && step ? { layer: step.layer, part: step.part } : null;

  return (
    <div className={inspector.editor}>
      <NetworkCanvas
        layout={layout}
        layerKeys={layerKeys}
        selected={selected}
        onSelect={setSelected}
        nameOf={(target) => {
          const item = analysis.layers[target.layer];
          return item ? networkTargetName(item, target.part) : '';
        }}
        modes={[
          { id: 'architecture', label: 'Architecture' },
          { id: 'weights', label: 'Weights' },
          { id: 'pass', label: 'Pass' },
        ]}
        mode={mode}
        onModeChange={(next) => {
          setMode(next);
          rememberMode(model.source, next);
          if (next === 'pass') setPassWanted(true);
        }}
        active={active}
        paint={mode === 'pass' ? passPaint : weightsPaint}
        // In a pass the calculation card holds the numbers; the key is for the weights.
        legend={
          mode === 'weights' ? (
            <WeightsLegend filters={analysis.components.convolution > 0} />
          ) : null
        }
        focus={player.focus}
        onPick={player.pick}
        note={
          <NetworkPassNote
            spec={spec}
            demo={demo}
            pass={pass}
            player={player}
            prepared={prepared}
          />
        }
      >
        {mode === 'pass' ? (
          <NetworkPassOverlay
            spec={spec}
            demo={demo}
            pass={pass}
            player={player}
            prepared={prepared}
            onValue={onValue}
            weightsNote={weightsNote}
            onToggleUnit={toggleUnit}
            canSilence={canSilence}
          />
        ) : null}
      </NetworkCanvas>
      <SidePanel>
        <NetworkPanel
          model={model}
          spec={spec}
          analysis={analysis}
          mode={mode}
          selected={selected}
          onSelect={setSelected}
          weights={weights}
          weightsNote={weightsNote}
          ablations={ablations}
          changes={changes}
          ablationLines={ablationLines}
          demo={demo}
          input={prepared.result?.input ?? null}
          onSpec={(next) => update(model.source, { spec: next })}
          onAblations={(next) => update(model.source, { ablations: next })}
          onReset={() => reset(model.source)}
        />
      </SidePanel>
    </div>
  );
}

interface PanelProps {
  model: WorkbenchModel;
  spec: NetworkSpec;
  analysis: NetworkAnalysis;
  mode: ViewMode;
  selected: NetworkTarget | null;
  onSelect(target: NetworkTarget | null): void;
  weights: NetworkWeights;
  weightsNote: string;
  ablations: Ablations;
  changes: string[];
  ablationLines: string[];
  demo: ReturnType<typeof demoFor>;
  input: PassInput | null;
  onSpec(spec: NetworkSpec): void;
  onAblations(ablations: Ablations): void;
  onReset(): void;
}

/** The model panel: the selected layer to edit, the parameters, export and the sources. */
function NetworkPanel({
  model,
  spec,
  analysis,
  mode,
  selected,
  onSelect,
  weights,
  weightsNote,
  ablations,
  changes,
  ablationLines,
  demo,
  input,
  onSpec,
  onAblations,
  onReset,
}: PanelProps) {
  const entry = selected ? analysis.layers[selected.layer] : undefined;
  // An edit drops a layer's note, and it comes back once the layer is as published again.
  const published = entry && model.spec.layers.find((layer) => layer.name === entry.layer.name);
  const note =
    entry?.layer.note ??
    (published && sameLayer(published, entry.layer) ? published.note : undefined);
  const architecture: DetailRow[] = [...model.facts, ...layerCountRows(analysis)];
  if (analysis.connections) architecture.push(['Connections', count(analysis.connections)]);

  return (
    <>
      {entry && selected ? (
        <section className={inspector.section} aria-label="Selected layer">
          <h3 className={inspector.heading}>{entry.layer.name}</h3>
          <Rows rows={networkLayerRows(entry, selected.part)} />
          {note ? <p className={inspector.note}>{note}</p> : null}
          {mode === 'weights' ? (
            <>
              <h4 className={inspector.subheading}>Weights</h4>
              <LayerWeights
                spec={spec}
                weights={weights}
                layer={selected.layer}
                part={selected.part}
              />
            </>
          ) : (
            <LayerSettings
              spec={spec}
              published={model.spec}
              analysis={analysis}
              index={selected.layer}
              ablations={ablations}
              onSpec={onSpec}
              onAblations={onAblations}
              onRemoved={() => onSelect(null)}
            />
          )}
        </section>
      ) : null}

      {mode === 'weights' ? (
        <section className={inspector.section} aria-label="Weights">
          <h3 className={inspector.heading}>Weights</h3>
          <p className={inspector.note}>
            {weightsNote}{' '}
            {analysis.components.convolution > 0
              ? 'The view draws each convolution’s filters on its maps and colors each unit by the size of its incoming weights.'
              : 'The view colors each unit by the size of its incoming weights.'}
            {selected ? '' : ' Select a layer to see its values.'}
          </p>
        </section>
      ) : null}

      <Parameters total={analysis.total} components={analysis.components} />

      <section className={inspector.section} aria-label="Architecture">
        <div className={inspector.headingRow}>
          <h3 className={inspector.heading}>Architecture</h3>
          <button
            type="button"
            className={inspector.secondary}
            disabled={!changes.length && !ablationLines.length}
            onClick={onReset}
          >
            <RotateCcw size={13} strokeWidth={1.8} />
            Reset
          </button>
        </div>
        <Rows rows={architecture} />
        {model.note ? <p className={inspector.note}>{model.note}</p> : null}
        <p className={inspector.note}>
          {selected
            ? 'Change the selected layer’s settings above; the view rebuilds as you type.'
            : 'Select a layer in the view to change its settings, switch it off, or add a layer after it.'}{' '}
          The pass and the exported code use your changes.
        </p>
        {changes.length || ablationLines.length ? (
          <ul className={inspector.changeList}>
            {changes.map((line) => (
              <li key={line}>{line}</li>
            ))}
            {ablationLines.map((line) => (
              <li key={line} data-ablation>
                {line}
              </li>
            ))}
          </ul>
        ) : null}
      </section>

      <NetworkExport
        id={model.id}
        title={model.name}
        spec={spec}
        analysis={analysis}
        demo={demo}
        weights={weights}
        input={input}
        changes={changes}
        ablationLines={ablationLines}
        ablations={ablations}
      />

      {model.about.length ? (
        <section className={inspector.section}>
          <h3 className={inspector.heading}>Source</h3>
          <Rows rows={model.about} />
        </section>
      ) : null}

      {model.papers ? <PapersSection source={model.source} /> : null}
    </>
  );
}
