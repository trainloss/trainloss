import { invoke } from '../lib/bridge';
import { useEditors } from '../state/editors';
import { useLayout } from '../state/layout';
import { notifyError } from '../state/notifications';
import { saveFile } from './actions';

export function isPythonFile(path: string): boolean {
  return /\.pyw?$/i.test(path);
}

/** The Python file in the active tab, if there is one. */
export function activePythonFile(): string | null {
  const { tabs, activeId } = useEditors.getState();
  const tab = tabs.find((candidate) => candidate.id === activeId);
  return tab?.input.kind === 'file' && isPythonFile(tab.input.path) ? tab.input.path : null;
}

/** Saves a Python file and runs it in the terminal. */
export async function runPythonFile(path: string): Promise<void> {
  try {
    const tab = useEditors
      .getState()
      .tabs.find((candidate) => candidate.input.kind === 'file' && candidate.input.path === path);
    if (tab?.dirty) await saveFile(path);
    useLayout.getState().showPanel('terminal');
    const [{ runInTerminal }, { pythonCommand }, interpreter] = await Promise.all([
      import('../views/terminal/terminals'),
      import('../views/terminal/command'),
      invoke('engine:interpreter'),
    ]);
    await runInTerminal((shell) => pythonCommand(path, shell, interpreter?.path ?? null));
  } catch (error) {
    notifyError(error);
  }
}
