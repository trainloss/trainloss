import '@xterm/xterm/css/xterm.css';
import { Plus, Trash2 } from 'lucide-react';
import { useEffect, useRef } from 'react';
import { createPortal } from 'react-dom';
import { EmptyState } from '../../ui/EmptyState';
import { IconButton } from '../../ui/IconButton';
import styles from './TerminalPanel.module.css';
import {
  fitSession,
  getSession,
  killTerminal,
  newTerminal,
  setActive,
  show,
  useTerminals,
} from './terminals';

let opened = false;

/** The terminal view of the panel. Its actions render into the panel's header. */
export function TerminalPanel({ actions }: { actions: HTMLElement | null }) {
  const host = useRef<HTMLDivElement>(null);
  const list = useTerminals((state) => state.list);
  const active = useTerminals((state) => state.active);
  const error = useTerminals((state) => state.error);

  // The first time the view is shown, it starts a terminal.
  useEffect(() => {
    if (opened) return;
    opened = true;
    if (!useTerminals.getState().list.length) void newTerminal();
  }, []);

  useEffect(() => {
    const element = host.current;
    const session = getSession(active);
    if (!element || !session) return;
    element.replaceChildren(session.element);
    show(session);
    session.term.focus();
    let frame = 0;
    const observer = new ResizeObserver(() => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => fitSession(session));
    });
    observer.observe(element);
    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
      session.element.remove();
    };
  }, [active]);

  const toolbar = (
    <>
      {list.length > 1 ? (
        <select
          className={styles.select}
          aria-label="Terminal"
          value={active ?? ''}
          onChange={(event) => setActive(Number(event.target.value))}
        >
          {list.map((entry, index) => (
            <option key={entry.id} value={entry.id}>
              {`${index + 1}: ${entry.title}`}
            </option>
          ))}
        </select>
      ) : null}
      <IconButton label="New terminal" size="sm" onClick={() => void newTerminal()}>
        <Plus size={14} strokeWidth={1.8} />
      </IconButton>
      <IconButton
        label="Kill terminal"
        size="sm"
        disabled={active === null}
        onClick={() => active !== null && killTerminal(active)}
      >
        <Trash2 size={13} strokeWidth={1.8} />
      </IconButton>
    </>
  );

  return (
    <>
      {actions ? createPortal(toolbar, actions) : null}
      {error && !list.length ? <EmptyState message={error} /> : null}
      {!error && !list.length ? <EmptyState message="No terminal" /> : null}
      <div ref={host} className={styles.host} hidden={!list.length} />
    </>
  );
}
