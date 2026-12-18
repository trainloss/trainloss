import type { ArchitectureSpec } from '@trainloss/models';
import type { ElementTarget } from '@trainloss/viz';
import { useState } from 'react';
import type { ModelInfo } from '@shared/models';
import { ArchitectureCanvas, type WeightStatus } from '../ArchitectureCanvas';
import { targetName, tensorsFor } from '../describe';
import inspector from '../ModelEditor.module.css';
import { WeightsSection } from '../WeightsSection';
import own from './Transformer.module.css';
import { TransformerWeights } from './TransformerWeights';

type WeightsView = 'norms' | 'tensors';

const VIEWS: { id: WeightsView; label: string }[] = [
  { id: 'norms', label: 'Norms in 3D' },
  { id: 'tensors', label: 'Tensors' },
];

/** Every head and MLP unit colored by its weight norm, with the selected part's tensors beside it. */
function WeightNorms({ spec, info }: { spec: ArchitectureSpec; info: ModelInfo | null }) {
  const [status, setStatus] = useState<WeightStatus>({ state: 'idle' });
  const [attempt, setAttempt] = useState(0);
  const [selected, setSelected] = useState<ElementTarget | null>(null);
  const tensors = selected && info ? tensorsFor(selected, info.tensors, spec) : [];

  return (
    <div className={inspector.editor}>
      <ArchitectureCanvas
        spec={spec}
        info={info}
        mode="weights"
        weightStatus={status}
        selected={selected}
        onSelect={setSelected}
        onModeChange={() => undefined}
        onWeightStatus={setStatus}
        weightAttempt={attempt}
        tokens={null}
        selectedToken={null}
        tokenVector={null}
        onSelectToken={() => undefined}
        inference={null}
        showModes={false}
      />
      <aside className={inspector.inspector} aria-label="Selected part">
        <section className={inspector.section}>
          <h3 className={inspector.heading}>
            {selected ? targetName(selected, spec) : 'Weight norms'}
          </h3>
          <p className={inspector.note}>
            {selected
              ? tensors.length
                ? 'The tensors that hold this part’s weights.'
                : 'This part has no weights of its own.'
              : `Each attention head and MLP unit is colored by the norm of its weights, read from the checkpoint. Click a layer to bring it forward, then a head or unit to see its tensors.${
                  info && !info.path
                    ? ' A Hub model is read one layer at a time: the layer in front is read when you select it.'
                    : ''
                }`}
          </p>
        </section>
        {info ? (
          <WeightsSection
            info={info}
            tensors={tensors}
            status={status}
            onRetry={() => setAttempt((value) => value + 1)}
          />
        ) : null}
      </aside>
    </div>
  );
}

/** A transformer checkpoint's weights: norms drawn on the 3D model, or each tensor's values. */
export function WeightsTab({ spec, info }: { spec: ArchitectureSpec; info: ModelInfo | null }) {
  const [view, setView] = useState<WeightsView>('norms');
  return (
    <div className={own.weightsTab}>
      <div className={own.viewSwitch} role="tablist" aria-label="Weights views">
        {VIEWS.map((entry) => (
          <button
            key={entry.id}
            type="button"
            role="tab"
            aria-selected={view === entry.id}
            onClick={() => setView(entry.id)}
          >
            {entry.label}
          </button>
        ))}
      </div>
      <div className={own.weightsBody}>
        {view === 'norms' ? (
          <WeightNorms spec={spec} info={info} />
        ) : (
          <TransformerWeights info={info} />
        )}
      </div>
    </div>
  );
}
