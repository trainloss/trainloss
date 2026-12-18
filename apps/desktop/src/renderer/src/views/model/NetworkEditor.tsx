import {
  analyzeNetwork,
  moduleComponent,
  networkFromTensors,
  type NetworkComponent,
  type NetworkLandmark,
} from '@trainloss/models';
import { checkpointLayout, sequenceLayout, type NetworkTarget } from '@trainloss/viz';
import { useMemo, useState } from 'react';
import type { ModelInfo } from '@shared/models';
import { count, formatBytes } from '../../lib/format';
import { EmptyState } from '../../ui/EmptyState';
import type { DetailRow } from './describe';
import { Rows } from './InspectorParts';
import styles from './ModelEditor.module.css';
import { NetworkCanvas } from './NetworkCanvas';
import {
  layerCountRows,
  moduleRows,
  NETWORK_COMPONENT_LABELS,
  networkLayerRows,
  networkTargetName,
} from './network-describe';

type Components = Partial<Record<NetworkComponent | 'other', number>>;

function Breakdown({ components, total }: { components: Components; total: number }) {
  const entries = Object.entries(components).filter(([, value]) => value && value > 0) as [
    NetworkComponent | 'other',
    number,
  ][];
  if (!total) return null;
  return (
    <div>
      <div className={styles.bar} role="img" aria-label="Parameters by kind of layer">
        {entries.map(([component, value]) => (
          <span
            key={component}
            data-component={component}
            style={{ width: `${(value / total) * 100}%` }}
          />
        ))}
      </div>
      <dl className={styles.rows}>
        {entries.map(([component, value]) => (
          <div key={component} className={styles.row}>
            <dt>
              <span className={styles.swatch} data-component={component} />
              {NETWORK_COMPONENT_LABELS[component]}
            </dt>
            <dd>
              {count(value)} · {((value / total) * 100).toFixed(1)}%
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function Parameters({ total, components }: { total: number; components: Components }) {
  return (
    <section className={styles.section}>
      <h3 className={styles.heading}>Parameters</h3>
      <p className={styles.total}>{count(total)}</p>
      <Breakdown components={components} total={total} />
    </section>
  );
}

/** A built-in network from before transformer language models, drawn from its paper. */
function LandmarkNetwork({ landmark }: { landmark: NetworkLandmark }) {
  const analysis = useMemo(() => analyzeNetwork(landmark.network), [landmark]);
  const layout = useMemo(() => sequenceLayout(analysis), [analysis]);
  const [selected, setSelected] = useState<NetworkTarget | null>(null);
  const entry = selected ? analysis.layers[selected.layer] : undefined;

  const architecture: DetailRow[] = [
    ['Input', landmark.input],
    ['Output', landmark.output],
    ...layerCountRows(analysis),
  ];
  if (analysis.connections) architecture.push(['Connections', count(analysis.connections)]);
  if (landmark.reported) architecture.push(['Reported', landmark.reported]);

  return (
    <div className={styles.editor}>
      <NetworkCanvas
        layout={layout}
        selected={selected}
        onSelect={setSelected}
        nameOf={(target) => {
          const item = analysis.layers[target.layer];
          return item ? networkTargetName(item, target.part) : '';
        }}
      />
      <aside className={styles.inspector} aria-label="Model details">
        {entry && selected ? (
          <section className={styles.section}>
            <h3 className={styles.heading}>{entry.layer.name}</h3>
            <Rows rows={networkLayerRows(entry, selected.part)} />
            {entry.layer.note ? <p className={styles.note}>{entry.layer.note}</p> : null}
          </section>
        ) : null}

        <Parameters total={analysis.total} components={analysis.components} />

        <section className={styles.section}>
          <h3 className={styles.heading}>Architecture</h3>
          <Rows rows={architecture} />
          {landmark.note ? <p className={styles.note}>{landmark.note}</p> : null}
        </section>

        <section className={styles.section}>
          <h3 className={styles.heading}>Source</h3>
          <Rows
            rows={[
              ['Organization', landmark.organization],
              ['Released', String(landmark.released)],
              ['Training data', landmark.trainingData],
            ]}
          />
          <ul className={styles.links}>
            <li>
              <a href={landmark.source.url} target="_blank" rel="noreferrer">
                {landmark.source.title}
              </a>
            </li>
          </ul>
        </section>
      </aside>
    </div>
  );
}

/**
 * A checkpoint whose architecture TrainLoss has no description for, drawn from the
 * names and shapes of its tensors.
 */
function CheckpointNetworkView({ info, reason }: { info: ModelInfo; reason: string | null }) {
  const network = useMemo(() => networkFromTensors(info.tensors), [info]);
  const layout = useMemo(() => checkpointLayout(network), [network]);
  const [selected, setSelected] = useState<NetworkTarget | null>(null);
  const module = selected ? network.modules[selected.layer] : undefined;

  if (!network.modules.length) return <EmptyState message="The checkpoint has no weights" />;

  const modelType =
    typeof info.config?.['model_type'] === 'string' ? info.config['model_type'] : null;
  const blocks = new Set(network.modules.map((item) => item.block).filter(Boolean)).size;
  const weightBytes = info.files
    .filter((file) => file.name.endsWith('.safetensors'))
    .reduce((sum, file) => sum + file.size, 0);
  const dtypes = [...new Set(info.tensors.map((tensor) => tensor.dtype))];
  const components: Components = {};
  for (const item of network.modules) {
    const key = moduleComponent(item);
    components[key] = (components[key] ?? 0) + item.parameters;
  }

  return (
    <div className={styles.editor}>
      <NetworkCanvas
        layout={layout}
        selected={selected}
        onSelect={setSelected}
        nameOf={(target) => network.modules[target.layer]?.path ?? ''}
      />
      <aside className={styles.inspector} aria-label="Model details">
        {module ? (
          <section className={styles.section}>
            <h3 className={styles.heading} title={module.path}>
              {module.path}
            </h3>
            <Rows rows={moduleRows(module)} />
            <ul className={styles.tensors}>
              {module.tensors.map((tensor) => (
                <li key={tensor.name}>
                  <span className={styles.tensorName} title={tensor.name}>
                    {tensor.name}
                  </span>
                  <span className={styles.tensorShape}>
                    {tensor.shape.join(' × ')} {tensor.dtype}
                  </span>
                </li>
              ))}
            </ul>
          </section>
        ) : null}

        <Parameters total={network.total} components={components} />

        <section className={styles.section}>
          <h3 className={styles.heading}>Architecture</h3>
          <Rows
            rows={[
              ['Model type', modelType ?? 'Not given'],
              ['Modules', count(network.modules.length)],
              ['Repeated blocks', count(blocks)],
            ]}
          />
          <p className={styles.note}>
            {reason ? `${reason}. ` : ''}This view is built from the checkpoint&apos;s tensor names
            and shapes. Modules appear in the order their names suggest.
          </p>
        </section>

        <section className={styles.section}>
          <h3 className={styles.heading}>Checkpoint</h3>
          <Rows
            rows={[
              ['Tensors', count(info.tensors.length)],
              ['Data types', dtypes.join(', ') || 'None'],
              ['Weight files', weightBytes ? formatBytes(weightBytes) : 'None'],
              ...(network.bufferElements
                ? ([['Stored statistics', count(network.bufferElements)]] as DetailRow[])
                : []),
              ...(info.revision ? ([['Revision', info.revision.slice(0, 12)]] as DetailRow[]) : []),
            ]}
          />
        </section>
      </aside>
    </div>
  );
}

export function NetworkEditor(
  props: { landmark: NetworkLandmark } | { info: ModelInfo; reason: string | null },
) {
  if ('landmark' in props) return <LandmarkNetwork landmark={props.landmark} />;
  return <CheckpointNetworkView info={props.info} reason={props.reason} />;
}
