import {
  analyzeNetwork,
  demoFor,
  describeAblations,
  describeChanges,
  fitAblations,
  isPerceptron,
  networkParameters,
  NetworkWeights,
  NO_ABLATIONS,
  planPass,
  type NetworkSpec,
} from '@trainloss/models';
import { useMemo, useState } from 'react';
import { useModelEdits } from '../../../state/model-edits';
import type { DetailRow } from '../describe';
import { ModelShell, rememberedTab, rememberTab, type ModelTab } from '../ModelShell';
import { NetworkStructure } from '../NetworkEditor';
import { PapersView } from '../PapersView';
import { CodeView } from './CodeView';
import { EditView, silenceable } from './EditView';
import { firstValue, inputShape, prepareInput, valueKey, type InputValue } from './input';
import { PassView } from './PassView';
import { useShippedWeights } from './shipped-weights';
import { usePass, type PassRun } from './usePass';
import { WeightsView } from './WeightsView';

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

/** A network's views: structure, a pass with an input, weights, edits, code and papers. */
export function NetworkWorkbench({ model }: { model: WorkbenchModel }) {
  const edits = useModelEdits((state) => state.bySource[model.source]);
  const update = useModelEdits((state) => state.update);
  const reset = useModelEdits((state) => state.reset);
  const [tab, setTab] = useState<ModelTab>(() => rememberedTab(model.source));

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

  const plan = useMemo(() => planPass(spec), [spec]);
  const ablations = useMemo(
    () => fitAblations(edits?.ablations ?? NO_ABLATIONS, new Set(plan.map((step) => step.id))),
    [edits?.ablations, plan],
  );
  const demo = useMemo(() => demoFor(model.id, spec), [model.id, spec]);
  const shipped = useShippedWeights(demo.weights);
  const perceptron = isPerceptron(spec);

  // The pass runs once it is wanted: on the Pass tab, or for weights trained in the app.
  const wants = (view: ModelTab) =>
    view === 'pass' || (perceptron && (view === 'weights' || view === 'code'));
  const [passWanted, setPassWanted] = useState(() => wants(tab));

  // An input made for one input shape is dropped when an edit changes the shape.
  const shapeKey = JSON.stringify(inputShape(spec));
  const fallback = useMemo(() => firstValue(demo, spec), [demo, shapeKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const [chosen, setChosen] = useState<{ shape: string; value: InputValue } | null>(null);
  const value = chosen && chosen.shape === shapeKey ? chosen.value : fallback;
  const prepared = useMemo(() => {
    try {
      return prepareInput(demo, spec, value);
    } catch {
      return null;
    }
  }, [demo, spec, value]);

  const run = useMemo((): PassRun | null => {
    if (!passWanted || !prepared || (demo.weights && !shipped)) return null;
    return {
      input: prepared.input,
      spec,
      ablations,
      trained: shipped?.tensors ?? new Map(),
      perceptron,
      key: `${JSON.stringify(spec)}|${JSON.stringify(ablations)}|${valueKey(value)}|${shipped ? 'trained' : ''}`,
    };
  }, [passWanted, prepared, demo.weights, shipped, spec, ablations, perceptron, value]);
  const pass = usePass(run);

  const weights = useMemo(() => {
    const trained = new Map(shipped?.tensors ?? []);
    for (const [key, values] of pass.trained?.tensors ?? []) trained.set(key, values);
    return new NetworkWeights(networkParameters(spec, analysis), trained);
  }, [spec, analysis, shipped, pass.trained]);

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
  const resized =
    changes.length > 0 &&
    weights.parameters.some((tensor) => weights.origin(tensor.key) !== 'trained');
  const weightsNote = loadingWeights
    ? 'Loading the trained weights.'
    : shipped
      ? `${shipped.note}${resized ? ' Layers whose size you changed start untrained.' : ''}`
      : pass.trained
        ? pass.trained.note
        : perceptron
          ? 'The response layer is trained in the app with the perceptron rule when the pass first runs; the wiring before it is random and fixed, as on the machine.'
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

  const tabs: ModelTab[] = ['structure', 'pass', 'weights', 'edit', 'code'];
  if (model.papers) tabs.push('papers');

  return (
    <ModelShell
      tabs={tabs}
      active={tab}
      onTab={(next) => {
        setTab(next);
        rememberTab(model.source, next);
        if (wants(next)) setPassWanted(true);
      }}
      badges={{ edit: changes.length + ablationLines.length }}
      status={
        changes.length || ablationLines.length
          ? 'Edited: every view shows the edited model'
          : pass.running
            ? `Running step ${pass.steps.length + 1} of ${plan.length}`
            : null
      }
    >
      {tab === 'structure' ? (
        <NetworkStructure
          analysis={analysis}
          facts={model.facts}
          note={model.note}
          about={model.about}
        />
      ) : null}
      {tab === 'pass' ? (
        <PassView
          spec={spec}
          analysis={analysis}
          demo={demo}
          weights={weights}
          ablations={ablations}
          pass={pass}
          value={value}
          onValue={(next) => setChosen({ shape: shapeKey, value: next })}
          onToggleUnit={toggleUnit}
          canSilence={(stepId) => {
            const step = plan.find((entry) => entry.id === stepId);
            return Boolean(
              step && silenceable(spec, step) && !analysis.layers[step.layer]!.sequence,
            );
          }}
          weightsNote={weightsNote}
        />
      ) : null}
      {tab === 'weights' ? (
        <WeightsView spec={spec} analysis={analysis} weights={weights} note={weightsNote} />
      ) : null}
      {tab === 'edit' ? (
        <EditView
          original={model.spec}
          spec={spec}
          ablations={ablations}
          onSpec={(next) => update(model.source, { spec: next })}
          onAblations={(next) => update(model.source, { ablations: next })}
          onReset={() => reset(model.source)}
          weightsNote={
            shipped
              ? 'Layers keep their trained weights while their sizes stay the same; a layer whose size changes starts untrained.'
              : 'A layer whose size changes gets new untrained values.'
          }
        />
      ) : null}
      {tab === 'code' ? (
        <CodeView
          id={model.id}
          title={model.name}
          spec={spec}
          analysis={analysis}
          demo={demo}
          weights={weights}
          input={prepared?.input ?? null}
          changes={changes}
          ablationLines={ablationLines}
          ablations={ablations}
        />
      ) : null}
      {tab === 'papers' ? <PapersView modelId={model.id} name={model.name} /> : null}
    </ModelShell>
  );
}
