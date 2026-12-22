import { useEffect, useRef, type ReactNode } from 'react';
import { useLayout } from '../../state/layout';
import { useTabScroll } from '../../state/tab-memory';
import { AgentActions, AgentBody } from '../../workbench/AgentPanel';
import { Splitter } from '../../workbench/Splitter';
import styles from './SidePanel.module.css';

/**
 * The column beside a model's 3D view: the model's details, and the agent as a second
 * tab. While a model is open the agent opens here instead of in a column of its own, so
 * opening it never squeezes the view.
 */
export function SidePanel({ children }: { children: ReactNode }) {
  const agentVisible = useLayout((state) => state.agentVisible);
  const showAgent = useLayout((state) => state.showAgent);
  const dockAgent = useLayout((state) => state.dockAgent);
  const width = useLayout((state) => state.modelPanelWidth);
  const setWidth = useLayout((state) => state.setModelPanelWidth);

  useEffect(() => dockAgent(), [dockAgent]);
  const details = useRef<HTMLDivElement>(null);
  useTabScroll(details, !agentVisible);

  return (
    <>
      <Splitter
        orientation="vertical"
        size={width}
        direction={-1}
        onResize={setWidth}
        label="Resize the model panel"
      />
      <aside className={styles.panel} style={{ width }} aria-label="Model panel">
        <div className={styles.tabs} role="tablist" aria-label="Model panel">
          <button
            type="button"
            role="tab"
            className={styles.tab}
            aria-selected={!agentVisible}
            onClick={() => showAgent(false)}
          >
            Model
          </button>
          <button
            type="button"
            role="tab"
            className={styles.tab}
            aria-selected={agentVisible}
            onClick={() => showAgent(true)}
          >
            Agent
          </button>
          {agentVisible ? (
            <span className={styles.action}>
              <AgentActions />
            </span>
          ) : null}
        </div>
        {/* The details stay mounted under the agent, so switching back keeps their state. */}
        <div
          ref={details}
          className={styles.details}
          hidden={agentVisible}
          role="tabpanel"
          aria-label="Model"
        >
          {children}
        </div>
        {agentVisible ? (
          <div className={styles.agent} role="tabpanel" aria-label="Agent">
            <AgentBody />
          </div>
        ) : null}
      </aside>
    </>
  );
}
