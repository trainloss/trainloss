import { Ban, X } from 'lucide-react';
import { lazy, Suspense, useState } from 'react';
import { useLayout, type PanelView } from '../state/layout';
import { useOutput } from '../state/output';
import { IconButton } from '../ui/IconButton';
import { OutputView } from './OutputView';
import styles from './Panel.module.css';

const TerminalPanel = lazy(() =>
  import('../views/terminal/TerminalPanel').then((module) => ({
    default: module.TerminalPanel,
  })),
);

const VIEWS: { id: PanelView; label: string }[] = [
  { id: 'terminal', label: 'Terminal' },
  { id: 'output', label: 'Output' },
];

export function Panel() {
  const view = useLayout((state) => state.panelView);
  const showPanel = useLayout((state) => state.showPanel);
  const togglePanel = useLayout((state) => state.togglePanel);
  const clearOutput = useOutput((state) => state.clear);
  // The active view renders its own actions here.
  const [viewActions, setViewActions] = useState<HTMLDivElement | null>(null);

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
          <div ref={setViewActions} className={styles.actions} />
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
        {view === 'terminal' ? (
          <Suspense fallback={null}>
            <TerminalPanel actions={viewActions} />
          </Suspense>
        ) : (
          <OutputView />
        )}
      </div>
    </section>
  );
}
