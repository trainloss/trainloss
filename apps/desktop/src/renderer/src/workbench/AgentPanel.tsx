import { X } from 'lucide-react';
import { useLayout } from '../state/layout';
import { EmptyState } from '../ui/EmptyState';
import { IconButton } from '../ui/IconButton';
import styles from './AgentPanel.module.css';

export function AgentPanel() {
  const toggleAgent = useLayout((state) => state.toggleAgent);

  return (
    <aside className={styles.agent} aria-label="Agent">
      <header className={styles.header}>
        <h2 className={styles.title}>Agent</h2>
        <IconButton label="Close agent" size="sm" onClick={toggleAgent}>
          <X size={14} strokeWidth={1.8} />
        </IconButton>
      </header>
      <div className={styles.body}>
        <EmptyState message="No conversation" />
      </div>
    </aside>
  );
}
