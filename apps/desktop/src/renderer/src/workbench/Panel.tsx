import { Ban, X } from 'lucide-react';
import { useLayout, type PanelView } from '../state/layout';
import { useOutput } from '../state/output';
import { EmptyState } from '../ui/EmptyState';
import { IconButton } from '../ui/IconButton';
import { OutputView } from './OutputView';
import styles from './Panel.module.css';

const VIEWS: { id: PanelView; label: string }[] = [
  { id: 'terminal', label: 'Terminal' },
  { id: 'output', label: 'Output' },
];

export function Panel() {
  const view = useLayout((state) => state.panelView);
  const showPanel = useLayout((state) => state.showPanel);
  const togglePanel = useLayout((state) => state.togglePanel);
  const clearOutput = useOutput((state) => state.clear);

  return (
    <section className={styles.panel} aria-label="Panel">
      <header className={styles.header}>
        <div role="tablist" aria-label="Panel views" className={styles.tabs}>
          {VIEWS.map(({ id, label }) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={view === id}
              className={styles.tab}
              onClick={() => showPanel(id)}
            >
              {label}
            </button>
          ))}
        </div>
        <div className={styles.actions}>
          {view === 'output' ? (
            <IconButton label="Clear output" size="sm" onClick={clearOutput}>
              <Ban size={13} strokeWidth={1.8} />
            </IconButton>
          ) : null}
          <IconButton label="Close panel" size="sm" onClick={togglePanel}>
            <X size={14} strokeWidth={1.8} />
          </IconButton>
        </div>
      </header>
      <div className={styles.body} role="tabpanel">
        {view === 'terminal' ? <EmptyState message="No terminal" /> : <OutputView />}
      </div>
    </section>
  );
}
