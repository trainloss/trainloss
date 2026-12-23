import {
  Activity,
  Boxes,
  Database,
  Files,
  GitBranch,
  MessageSquare,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Settings,
} from 'lucide-react';
import { Fragment } from 'react';
import { formatBinding } from '../commands/keybindings';
import { useEditors } from '../state/editors';
import { useGit } from '../state/git';
import { useLayout, type SideView } from '../state/layout';
import { IconButton } from '../ui/IconButton';
import { openSearch } from '../views/search/store';
import { openSettings } from '../views/settings/section';
import styles from './ActivityBar.module.css';

const VIEWS: { id: SideView; label: string; icon: typeof Files; keys?: string }[] = [
  { id: 'explorer', label: 'Explorer', icon: Files, keys: 'Mod+Shift+E' },
  { id: 'git', label: 'Source control', icon: GitBranch, keys: 'Mod+Shift+G' },
  { id: 'models', label: 'Models', icon: Boxes, keys: 'Mod+Shift+M' },
  { id: 'datasets', label: 'Datasets', icon: Database },
  { id: 'runs', label: 'Runs', icon: Activity },
];

/** Opens the Search page, which is an editor and not a side view. */
function SearchButton() {
  const active = useEditors((state) => state.activeId === 'search');
  return (
    <IconButton
      label="Search models, datasets and papers"
      keys={formatBinding('Mod+K')}
      tooltipSide="right"
      size="lg"
      active={active}
      onClick={() => openSearch()}
    >
      <Search size={20} strokeWidth={1.6} />
    </IconButton>
  );
}

export function ActivityBar() {
  const sideView = useLayout((state) => state.sideView);
  const sideVisible = useLayout((state) => state.sideVisible);
  const agentVisible = useLayout((state) => state.agentVisible);
  const toggleSideView = useLayout((state) => state.toggleSideView);
  const toggleSide = useLayout((state) => state.toggleSide);
  const toggleAgent = useLayout((state) => state.toggleAgent);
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
          label={sideVisible ? 'Hide side bar' : 'Show side bar'}
          keys={formatBinding('Mod+B')}
          tooltipSide="right"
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
        {VIEWS.map(({ id, label, icon: Icon, keys }) => {
          const active = sideVisible && sideView === id;
          const badge = id === 'git' && changes ? changes : 0;
          return (
            <Fragment key={id}>
              <IconButton
                label={badge ? `${label}, ${badge} changed` : label}
                keys={keys ? formatBinding(keys) : null}
                tooltipSide="right"
                size="lg"
                active={active}
                aria-pressed={active}
                className={styles.item}
                onClick={() => toggleSideView(id)}
              >
                <Icon size={20} strokeWidth={1.6} />
                {badge ? (
                  <span className={styles.badge} aria-hidden>
                    {badge > 99 ? '99+' : badge}
                  </span>
                ) : null}
              </IconButton>
              {id === 'explorer' ? <SearchButton /> : null}
            </Fragment>
          );
        })}
      </div>
      <div className={styles.group}>
        <IconButton
          label="Agent"
          keys={formatBinding('Mod+Shift+A')}
          tooltipSide="right"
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
          keys={formatBinding('Mod+,')}
          tooltipSide="right"
          size="lg"
          className={styles.item}
          onClick={() => openSettings()}
        >
          <Settings size={20} strokeWidth={1.6} />
        </IconButton>
      </div>
    </nav>
  );
}
