import { Activity, Boxes, Database, Files, MessageSquare, Settings } from 'lucide-react';
import { useEditors } from '../state/editors';
import { useLayout, type SideView } from '../state/layout';
import { IconButton } from '../ui/IconButton';
import styles from './ActivityBar.module.css';

const VIEWS: { id: SideView; label: string; icon: typeof Files }[] = [
  { id: 'explorer', label: 'Explorer', icon: Files },
  { id: 'models', label: 'Models', icon: Boxes },
  { id: 'datasets', label: 'Datasets', icon: Database },
  { id: 'runs', label: 'Runs', icon: Activity },
];

export function ActivityBar() {
  const sideView = useLayout((state) => state.sideView);
  const sideVisible = useLayout((state) => state.sideVisible);
  const agentVisible = useLayout((state) => state.agentVisible);
  const showSideView = useLayout((state) => state.showSideView);
  const toggleAgent = useLayout((state) => state.toggleAgent);
  const openEditor = useEditors((state) => state.open);

  return (
    <nav className={styles.bar} aria-label="Views">
      <div className={styles.group}>
        {VIEWS.map(({ id, label, icon: Icon }) => {
          const active = sideVisible && sideView === id;
          return (
            <IconButton
              key={id}
              label={label}
              size="lg"
              active={active}
              aria-pressed={active}
              className={styles.item}
              onClick={() => showSideView(id)}
            >
              <Icon size={20} strokeWidth={1.6} />
            </IconButton>
          );
        })}
      </div>
      <div className={styles.group}>
        <IconButton
          label="Agent"
          size="lg"
          active={agentVisible}
          aria-pressed={agentVisible}
          className={styles.item}
          onClick={toggleAgent}
        >
          <MessageSquare size={20} strokeWidth={1.6} />
        </IconButton>
        <IconButton
          label="Settings"
          size="lg"
          className={styles.item}
          onClick={() => openEditor({ kind: 'settings' })}
        >
          <Settings size={20} strokeWidth={1.6} />
        </IconButton>
      </div>
    </nav>
  );
}
