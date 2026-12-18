import type { ReactNode } from 'react';
import styles from './ModelShell.module.css';

export type ModelTab = 'structure' | 'pass' | 'weights' | 'tokenizer' | 'edit' | 'code' | 'papers';

export const TAB_LABELS: Record<ModelTab, { label: string; hint: string }> = {
  structure: { label: 'Structure', hint: 'The layers in 3D, with details for each' },
  pass: { label: 'Pass', hint: 'Send an input through the model one step at a time' },
  weights: { label: 'Weights', hint: 'Kernels, matrices and how the values are spread' },
  tokenizer: { label: 'Tokenizer', hint: 'How text becomes token IDs' },
  edit: { label: 'Edit', hint: 'Change settings and switch parts off' },
  code: { label: 'Code', hint: 'The model as code, and a notebook to run it' },
  papers: { label: 'Papers', hint: 'The research behind the model' },
};

const remembered = new Map<string, ModelTab>();

/** The tab a model was last left on, so reopening it comes back to the same view. */
export function rememberedTab(source: string, fallback: ModelTab = 'structure'): ModelTab {
  return remembered.get(source) ?? fallback;
}

export function rememberTab(source: string, tab: ModelTab): void {
  remembered.set(source, tab);
}

interface Props {
  tabs: ModelTab[];
  active: ModelTab;
  onTab(tab: ModelTab): void;
  /** Counts shown next to a tab, such as the number of edits. */
  badges?: Partial<Record<ModelTab, number>>;
  /** Shown at the right of the tab bar. */
  status?: ReactNode;
  children: ReactNode;
}

/** A model's views, one per tab, each filling the editor area. */
export function ModelShell({ tabs, active, onTab, badges = {}, status, children }: Props) {
  return (
    <div className={styles.shell}>
      <div className={styles.bar} role="tablist" aria-label="Model views">
        {tabs.map((tab) => (
          <button
            key={tab}
            type="button"
            role="tab"
            aria-selected={tab === active}
            className={styles.tab}
            title={TAB_LABELS[tab].hint}
            onClick={() => onTab(tab)}
          >
            {TAB_LABELS[tab].label}
            {badges[tab] ? <span className={styles.badge}>{badges[tab]}</span> : null}
          </button>
        ))}
        {status ? <div className={styles.status}>{status}</div> : null}
      </div>
      <div className={styles.content} role="tabpanel">
        {children}
      </div>
    </div>
  );
}
