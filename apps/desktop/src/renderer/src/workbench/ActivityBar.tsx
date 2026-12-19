import {
  Activity,
  Boxes,
  Database,
  Files,
  GitBranch,
  MessageSquare,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
} from 'lucide-react';
import { formatBinding } from '../commands/keybindings';
import { useEditors } from '../state/editors';
import { useGit } from '../state/git';
import { useLayout, type SideView } from '../state/layout';
import { IconButton } from '../ui/IconButton';
import styles from './ActivityBar.module.css';

const VIEWS: { id: SideView; label: string; icon: typeof Files }[] = [
  { id: 'explorer', label: 'Explorer', icon: Files },
  { id: 'git', label: 'Source control', icon: GitBranch },
  { id: 'models', label: 'Models', icon: Boxes },
  { id: 'datasets', label: 'Datasets', icon: Database },
  { id: 'runs', label: 'Runs', icon: Activity },
];

export function ActivityBar() {
  const sideView = useLayout((state) => state.sideView);
  const sideVisible = useLayout((state) => state.sideVisible);
  const agentVisible = useLayout((state) => state.agentVisible);
  const showSideView = useLayout((state) => state.showSideView);
  const toggleSide = useLayout((state) => state.toggleSide);
  const toggleAgent = useLayout((state) => state.toggleAgent);
  const openEditor = useEditors((state) => state.open);
  const changes = useGit((state) => {
    const view = state.overview;
    if (view?.state !== 'ready') return 0;
    return new Set(
      [...view.staged, ...view.unstaged, ...view.conflicted].map((change) => change.path),
    ).size;
  });

  return (
    <nav className={styles.bar} aria-label="Views">
      <div className={styles.group}>
        <IconButton
          label={`${sideVisible ? 'Hide' : 'Show'} the side bar (${formatBinding('Mod+B')})`}
          size="lg"
          aria-pressed={sideVisible}
          aria-controls="side-bar"
          className={styles.toggle}
          onClick={toggleSide}
        >
          {sideVisible ? (
            <PanelLeftClose size={19} strokeWidth={1.6} />
          ) : (
            <PanelLeftOpen size={19} strokeWidth={1.6} />
          )}
        </IconButton>
        <span className={styles.rule} aria-hidden="true" />
        {VIEWS.map(({ id, label, icon: Icon }) => {
          const active = sideVisible && sideView === id;
          const badge = id === 'git' && changes ? changes : 0;
          return (
            <IconButton
              key={id}
              label={badge ? `${label} (${badge} changed)` : label}
              size="lg"
              active={active}
              aria-pressed={active}
              className={styles.item}
              onClick={() => showSideView(id)}
            >
              <Icon size={20} strokeWidth={1.6} />
              {badge ? (
                <span className={styles.badge} aria-hidden>
                  {badge > 99 ? '99+' : badge}
                </span>
              ) : null}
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
