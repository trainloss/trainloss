import { ChevronDown, Play, X } from 'lucide-react';
import { useEffect, useRef, type KeyboardEvent, type MouseEvent } from 'react';
import { formatBinding } from '../commands/keybindings';
import { requestClose } from '../editor/actions';
import { isPythonFile, runPythonFile } from '../editor/run';
import { chooseTarget } from '../editor/targets';
import { useEditors, type EditorTab } from '../state/editors';
import { IconButton } from '../ui/IconButton';
import styles from './EditorArea.module.css';
import { EditorHost } from './EditorHost';
import { Shortcuts } from './Shortcuts';
import { tip } from '../ui/Tooltip';

function Tab({ tab, active }: { tab: EditorTab; active: boolean }) {
  const activate = useEditors((state) => state.activate);
  const onClose = (event: MouseEvent) => {
    event.stopPropagation();
    void requestClose(tab.id);
  };

  const onAuxClick = (event: MouseEvent) => {
    if (event.button === 1) void requestClose(tab.id);
  };

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === 'Enter' || event.key === ' ') activate(tab.id);
  };

  return (
    <div
      role="tab"
      tabIndex={active ? 0 : -1}
      aria-selected={active}
      className={styles.tab}
      data-active={active || undefined}
      data-missing={tab.missing || undefined}
      {...tip(
        tab.input.kind === 'file'
          ? `${tab.input.path}${tab.missing ? '\nDeleted from disk' : ''}`
          : tab.title,
        { overflow: tab.input.kind !== 'file' },
      )}
      onClick={() => activate(tab.id)}
      onAuxClick={onAuxClick}
      onKeyDown={onKeyDown}
    >
      <span className={styles.tabTitle}>{tab.title}</span>
      <button
        type="button"
        className={styles.tabClose}
        data-dirty={tab.dirty || undefined}
        aria-label={`Close ${tab.title}`}
        {...tip('Close', { keys: formatBinding('Mod+W') })}
        tabIndex={-1}
        onClick={onClose}
      >
        <X size={14} strokeWidth={1.8} />
      </button>
    </div>
  );
}

function PythonActions({ path }: { path: string }) {
  return (
    <div className={styles.actions}>
      <IconButton label="Run Python file" size="sm" onClick={() => void runPythonFile(path)}>
        <Play size={14} strokeWidth={1.8} />
      </IconButton>
      <IconButton label="Run on target" size="sm" onClick={() => void chooseTarget(path)}>
        <ChevronDown size={14} strokeWidth={1.8} />
      </IconButton>
    </div>
  );
}

export function EditorArea() {
  const tabs = useEditors((state) => state.tabs);
  const activeId = useEditors((state) => state.activeId);
  const active = tabs.find((tab) => tab.id === activeId) ?? null;
  const strip = useRef<HTMLDivElement>(null);
  const empty = tabs.length === 0;

  // The active tab stays in sight, however it became active and whatever size the strip gets.
  useEffect(() => {
    const element = strip.current;
    if (empty || !element) return;
    const observer = new ResizeObserver(() =>
      element
        .querySelector('[aria-selected="true"]')
        ?.scrollIntoView({ block: 'nearest', inline: 'nearest' }),
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [activeId, empty]);

  return (
    <section className={styles.area} aria-label="Editors">
      {empty ? null : (
        <div className={styles.strip}>
          <div
            ref={strip}
            role="tablist"
            aria-label="Open editors"
            className={styles.tabs}
            onWheel={(event) => {
              // A mouse wheel only turns up and down; the strip only moves sideways.
              if (!event.deltaX) event.currentTarget.scrollLeft += event.deltaY;
            }}
          >
            {tabs.map((tab) => (
              <Tab key={tab.id} tab={tab} active={tab.id === activeId} />
            ))}
          </div>
          {active?.input.kind === 'file' && isPythonFile(active.input.path) ? (
            <PythonActions path={active.input.path} />
          ) : null}
        </div>
      )}
      <div className={styles.content} role={active ? 'tabpanel' : undefined}>
        {active ? <EditorHost key={active.id} tab={active} /> : <Shortcuts />}
      </div>
    </section>
  );
}
