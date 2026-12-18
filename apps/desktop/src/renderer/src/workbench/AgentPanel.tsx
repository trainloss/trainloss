import { SquarePen, X } from 'lucide-react';
import { lazy, Suspense } from 'react';
import { invoke } from '../lib/bridge';
import { useLayout } from '../state/layout';
import { notifyError } from '../state/notifications';
import { IconButton } from '../ui/IconButton';
import styles from './AgentPanel.module.css';

// Loaded when the panel first opens, with the Markdown renderer it uses.
const AgentView = lazy(() =>
  import('../views/agent/AgentView').then((module) => ({ default: module.AgentView })),
);

/** The agent's conversation, without the panel around it, for views that give it a tab. */
export function AgentBody() {
  return (
    <div className={styles.body}>
      <Suspense fallback={null}>
        <AgentView />
      </Suspense>
    </div>
  );
}

/** Starts a new conversation. */
export function resetAgent(): void {
  invoke('agent:reset').catch(notifyError);
}

export function AgentPanel() {
  const toggleAgent = useLayout((state) => state.toggleAgent);

  return (
    <aside className={styles.agent} aria-label="Agent">
      <header className={styles.header}>
        <h2 className={styles.title}>Agent</h2>
        <div className={styles.actions}>
          <IconButton label="New conversation" size="sm" onClick={resetAgent}>
            <SquarePen size={14} strokeWidth={1.8} />
          </IconButton>
          <IconButton label="Close agent" size="sm" onClick={toggleAgent}>
            <X size={14} strokeWidth={1.8} />
          </IconButton>
        </div>
      </header>
      <AgentBody />
    </aside>
  );
}
