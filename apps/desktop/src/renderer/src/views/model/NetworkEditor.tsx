import { moduleComponent, networkFromTensors, type NetworkComponent } from '@trainloss/models';
import { checkpointLayout, type NetworkTarget } from '@trainloss/viz';
import { useMemo } from 'react';
import { useTabState } from '../../state/tab-memory';
import type { ModelInfo } from '@shared/models';
import { count, formatBytes } from '../../lib/format';
import { EmptyState } from '../../ui/EmptyState';
import type { DetailRow } from './describe';
import { Rows } from './InspectorParts';
import styles from './ModelEditor.module.css';
import { NetworkCanvas } from './NetworkCanvas';
import { moduleRows, NETWORK_COMPONENT_LABELS } from './network-describe';
import { ShowInSearch } from './ShowInSearch';
import { SidePanel } from './SidePanel';
import { tip } from '../../ui/Tooltip';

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

export function Parameters({ total, components }: { total: number; components: Components }) {
  return (
    <section className={styles.section}>
      <h3 className={styles.heading}>Parameters</h3>
      <p className={styles.total}>{count(total)}</p>
      <Breakdown components={components} total={total} />
    </section>
  );
}

interface NetworkEditorProps {
  info: ModelInfo;
  /** The model's repository on the Hugging Face Hub, if it has one. */
  repo: string | null;
  reason: string | null;
}

/**
 * A checkpoint whose architecture TrainLoss has no description for, drawn from the
 * names and shapes of its tensors.
 */
export function NetworkEditor({ info, repo, reason }: NetworkEditorProps) {
  const network = useMemo(() => networkFromTensors(info.tensors), [info]);
  const layout = useMemo(() => checkpointLayout(network), [network]);
  const [selected, setSelected] = useTabState<NetworkTarget | null>('selected', null);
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
      <SidePanel>
        {module ? (
          <section className={styles.section}>
            <h3 className={styles.heading} {...tip(module.path, { overflow: true })}>
              {module.path}
            </h3>
            <Rows rows={moduleRows(module)} />
            <ul className={styles.tensors}>
              {module.tensors.map((tensor) => (
                <li key={tensor.name}>
                  <span className={styles.tensorName} {...tip(tensor.name, { overflow: true })}>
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
          <ShowInSearch repo={repo} />
        </section>
      </SidePanel>
    </div>
  );
}
