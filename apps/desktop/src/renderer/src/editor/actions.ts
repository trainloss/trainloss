import { invoke } from '../lib/bridge';
import { useEditors } from '../state/editors';
import { notifyError } from '../state/notifications';
import { isNotebookPath, saveNotebook } from '../views/notebook/store';
import { saveDocument } from './documents';

export function saveFile(path: string): Promise<void> {
  return isNotebookPath(path) ? saveNotebook(path) : saveDocument(path);
}

export async function saveActiveEditor(): Promise<void> {
  const { tabs, activeId } = useEditors.getState();
  const tab = tabs.find((candidate) => candidate.id === activeId);
  if (tab?.input.kind !== 'file') return;
  try {
    await saveFile(tab.input.path);
  } catch (error) {
    notifyError(error);
  }
}

/** Closes a tab, asking whether to save first when it has unsaved changes. */
export async function requestClose(id: string): Promise<void> {
  const { tabs, close } = useEditors.getState();
  const tab = tabs.find((candidate) => candidate.id === id);
  if (!tab) return;
  if (tab.dirty && tab.input.kind === 'file') {
    const choice = await invoke('dialog:message', {
      message: `Save changes to ${tab.title}?`,
      detail: 'Unsaved changes are lost if the editor closes without saving.',
      buttons: ['Save', "Don't save", 'Cancel'],
      defaultId: 0,
      cancelId: 2,
    });
    if (choice === 2) return;
    if (choice === 0) {
      try {
        await saveFile(tab.input.path);
      } catch (error) {
        notifyError(error);
        return;
      }
    }
  }
  close(id);
}
