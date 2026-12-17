import { FitAddon } from '@xterm/addon-fit';
import { Terminal, type ITheme } from '@xterm/xterm';
import { create } from 'zustand';
import { errorMessage, invoke, subscribe } from '../../lib/bridge';
import { setting, useSettings } from '../../state/settings';

/**
 * Terminal sessions live here, outside React, so switching the panel to Output and back
 * keeps each terminal's screen and scrollback. Each session's element is moved into the
 * panel while it is shown.
 */
export interface Session {
  id: number;
  title: string;
  term: Terminal;
  fit: FitAddon;
  element: HTMLDivElement;
  opened: boolean;
}

interface TerminalsState {
  list: { id: number; title: string }[];
  active: number | null;
  error: string | null;
}

export const useTerminals = create<TerminalsState>()(() => ({
  list: [],
  active: null,
  error: null,
}));

const sessions = new Map<number, Session>();
let creating: Promise<void> | null = null;

const ANSI_NAMES = [
  'black',
  'red',
  'green',
  'yellow',
  'blue',
  'magenta',
  'cyan',
  'white',
  'brightBlack',
  'brightRed',
  'brightGreen',
  'brightYellow',
  'brightBlue',
  'brightMagenta',
  'brightCyan',
  'brightWhite',
] as const;

/** The terminal theme, read from the app's CSS variables. */
function theme(): ITheme {
  const style = getComputedStyle(document.documentElement);
  const read = (name: string) => style.getPropertyValue(name).trim();
  const colors: ITheme = {
    background: read('--bg-panel'),
    foreground: read('--ink'),
    cursor: read('--ink'),
    cursorAccent: read('--bg-panel'),
    selectionBackground: read('--editor-selection'),
  };
  ANSI_NAMES.forEach((name, index) => {
    colors[name] = read(`--ansi-${index}`);
  });
  return colors;
}

function fontFamily(): string {
  return getComputedStyle(document.documentElement).getPropertyValue('--font-mono').trim();
}

export function getSession(id: number | null): Session | undefined {
  return id === null ? undefined : sessions.get(id);
}

function remove(id: number): void {
  const session = sessions.get(id);
  if (!session) return;
  sessions.delete(id);
  session.term.dispose();
  session.element.remove();
  useTerminals.setState((state) => {
    const list = state.list.filter((entry) => entry.id !== id);
    const index = state.list.findIndex((entry) => entry.id === id);
    const active =
      state.active === id ? (list[Math.min(index, list.length - 1)]?.id ?? null) : state.active;
    return { list, active };
  });
}

/** Copies a selection with Ctrl+C and pastes with Ctrl+V, as on macOS with Command. */
function clipboardKeys(term: Terminal, event: KeyboardEvent): boolean {
  if (
    event.type !== 'keydown' ||
    !event.ctrlKey ||
    event.altKey ||
    window.trainloss.platform === 'darwin'
  ) {
    return true;
  }
  const key = event.key.toLowerCase();
  if (key === 'c' && term.hasSelection()) {
    void invoke('clipboard:write', term.getSelection());
    term.clearSelection();
    return false;
  }
  // Leaves the key to the browser, which pastes into the terminal.
  return key !== 'v';
}

export function newTerminal(): Promise<void> {
  creating ??= (async () => {
    try {
      const { id, shell } = await invoke('terminal:create', 80, 24);
      const element = document.createElement('div');
      element.style.height = '100%';
      const term = new Terminal({
        fontFamily: fontFamily(),
        fontSize: setting('editor.fontSize'),
        theme: theme(),
        cursorBlink: true,
        scrollback: 5000,
      });
      const fit = new FitAddon();
      term.loadAddon(fit);
      term.attachCustomKeyEventHandler((event) => clipboardKeys(term, event));
      term.onData((data) => void invoke('terminal:write', id, data));
      term.onResize(({ cols, rows }) => void invoke('terminal:resize', id, cols, rows));
      sessions.set(id, { id, title: shell, term, fit, element, opened: false });
      useTerminals.setState((state) => ({
        list: [...state.list, { id, title: shell }],
        active: id,
        error: null,
      }));
    } catch (error) {
      useTerminals.setState({ error: errorMessage(error) });
    } finally {
      creating = null;
    }
  })();
  return creating;
}

/** Types a command into the active terminal, starting one if none is open. */
export async function runInTerminal(command: (shell: string) => string): Promise<void> {
  if (!getSession(useTerminals.getState().active)) await newTerminal();
  const session = getSession(useTerminals.getState().active);
  if (!session) return;
  await invoke('terminal:write', session.id, `${command(session.title)}\r`);
  session.term.focus();
}

export function killTerminal(id: number): void {
  void invoke('terminal:kill', id);
}

export function setActive(id: number): void {
  useTerminals.setState({ active: id });
}

/** Opens a session into its element the first time it is shown, then fits it. */
export function show(session: Session): void {
  if (!session.opened) {
    session.term.open(session.element);
    session.opened = true;
  }
  fitSession(session);
}

export function fitSession(session: Session): void {
  if (!session.element.isConnected || !session.element.clientWidth) return;
  try {
    session.fit.fit();
  } catch {
    // The renderer is not ready until the element has a size.
  }
}

subscribe('terminal:data', ({ id, data }) => sessions.get(id)?.term.write(data));
subscribe('terminal:exit', ({ id }) => remove(id));

// Follows theme and font size changes.
new MutationObserver(() => {
  const colors = theme();
  for (const session of sessions.values()) session.term.options.theme = colors;
}).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

useSettings.subscribe((state, previous) => {
  const size = state.values['editor.fontSize'];
  if (size === previous.values['editor.fontSize']) return;
  for (const session of sessions.values()) {
    session.term.options.fontSize = size;
    fitSession(session);
  }
});
