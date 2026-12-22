import { lazy, Suspense, useEffect, useRef } from 'react';
import { CommandPalette } from '../commands/CommandPalette';
import { dispatchKeyboardEvent } from '../commands/registry';
import { answerAppCommands } from '../state/app-commands';
import { syncCustomModels } from '../state/custom-models';
import { useLayout } from '../state/layout';
import { useWorkspace } from '../state/workspace';
import { TooltipLayer } from '../ui/Tooltip';
import { useSettingsSection } from '../views/settings/section';
import { ActivityBar } from './ActivityBar';
import { AgentPanel } from './AgentPanel';
import { EditorArea } from './EditorArea';
import { Notifications } from './Notifications';
import { Panel } from './Panel';
import { SideBar } from './SideBar';
import { Splitter } from './Splitter';
import { StatusBar } from './StatusBar';
import { TitleBar } from './TitleBar';
import styles from './Workbench.module.css';

const SettingsModal = lazy(() =>
  import('../views/settings/SettingsModal').then((module) => ({
    default: module.SettingsModal,
  })),
);

/** The Settings window, loaded the first time it opens. */
function SettingsHost() {
  const open = useSettingsSection((state) => state.open);
  if (!open) return null;
  return (
    <Suspense fallback={null}>
      <SettingsModal />
    </Suspense>
  );
}

export function Workbench() {
  const sideVisible = useLayout((state) => state.sideVisible);
  const sideWidth = useLayout((state) => state.sideWidth);
  const setSideWidth = useLayout((state) => state.setSideWidth);
  const panelVisible = useLayout((state) => state.panelVisible);
  const panelHeight = useLayout((state) => state.panelHeight);
  const setPanelHeight = useLayout((state) => state.setPanelHeight);
  const agentVisible = useLayout((state) => state.agentVisible);
  // An open model shows the agent in its own side panel, as a tab.
  const agentDocked = useLayout((state) => state.agentDocks > 0);
  const agentWidth = useLayout((state) => state.agentWidth);
  const setAgentWidth = useLayout((state) => state.setAgentWidth);
  const workspaceName = useWorkspace((state) => state.workspace?.name);

  // In a small window both columns are narrower than their set widths. A drag starts by
  // setting them to what is shown, so only the edge being dragged moves.
  const side = useRef<HTMLDivElement>(null);
  const agent = useRef<HTMLDivElement>(null);
  const holdColumns = () => {
    if (sideVisible && side.current) setSideWidth(side.current.offsetWidth);
    if (agent.current) setAgentWidth(agent.current.offsetWidth);
  };

  useEffect(() => {
    syncCustomModels();
    answerAppCommands();
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      dispatchKeyboardEvent(event);
    };
    window.addEventListener('keydown', onKeyDown, { capture: true });
    return () => window.removeEventListener('keydown', onKeyDown, { capture: true });
  }, []);

  return (
    <div className={styles.workbench}>
      <TitleBar title={workspaceName ?? 'TrainLoss'} />
      <div className={styles.main}>
        <ActivityBar />
        {/* The side bar stays mounted and slides out of view, so it keeps its scroll and state. */}
        <div
          ref={side}
          id="side-bar"
          className={styles.side}
          data-collapsed={!sideVisible || undefined}
          style={{ width: sideWidth, marginLeft: sideVisible ? 0 : -sideWidth }}
          aria-hidden={!sideVisible}
          inert={!sideVisible}
        >
          <SideBar />
        </div>
        {sideVisible ? (
          <Splitter
            orientation="vertical"
            size={sideWidth}
            direction={1}
            onStart={holdColumns}
            onResize={setSideWidth}
            label="Resize side bar"
          />
        ) : null}
        <div className={styles.center} data-model={agentDocked || undefined}>
          <div className={styles.editors}>
            <EditorArea />
          </div>
          {panelVisible ? (
            <>
              <Splitter
                orientation="horizontal"
                size={panelHeight}
                direction={-1}
                onResize={setPanelHeight}
                label="Resize panel"
              />
              <div className={styles.panel} style={{ height: panelHeight }}>
                <Panel />
              </div>
            </>
          ) : null}
        </div>
        {agentVisible && !agentDocked ? (
          <>
            <Splitter
              orientation="vertical"
              size={agentWidth}
              direction={-1}
              onStart={holdColumns}
              onResize={setAgentWidth}
              label="Resize agent"
            />
            <div ref={agent} className={styles.agent} style={{ width: agentWidth }}>
              <AgentPanel />
            </div>
          </>
        ) : null}
      </div>
      <StatusBar />
      <CommandPalette />
      <SettingsHost />
      <Notifications />
      <TooltipLayer />
    </div>
  );
}
