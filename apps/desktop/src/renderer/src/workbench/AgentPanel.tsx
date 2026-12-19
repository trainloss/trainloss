import { History, SquarePen, X } from 'lucide-react';
import { lazy, Suspense } from 'react';
import { useLayout } from '../state/layout';
import { IconButton } from '../ui/IconButton';
import { newConversation, showConversations, useAgentPage } from '../views/agent/store';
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

/** The project's conversations and a new one, for every place the agent shows. */
export function AgentActions({ className }: { className?: string }) {
  const page = useAgentPage((state) => state.page);
  return (
    <>
      <IconButton
        label="Conversations"
        size="sm"
        className={className}
        active={page === 'history'}
        onClick={() => showConversations(page !== 'history')}
      >
        <History size={14} strokeWidth={1.8} />
      </IconButton>
      <IconButton
        label="New conversation"
        size="sm"
        className={className}
        onClick={newConversation}
      >
        <SquarePen size={14} strokeWidth={1.8} />
      </IconButton>
    </>
  );
}

export function AgentPanel() {
  const toggleAgent = useLayout((state) => state.toggleAgent);

  return (
    <aside className={styles.agent} aria-label="Agent">
      <header className={styles.header}>
        <h2 className={styles.title}>Agent</h2>
        <div className={styles.actions}>
          <AgentActions />
          <IconButton label="Close agent" size="sm" onClick={toggleAgent}>
            <X size={14} strokeWidth={1.8} />
          </IconButton>
        </div>
      </header>
      <AgentBody />
    </aside>
  );
}
