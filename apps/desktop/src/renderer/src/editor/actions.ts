import { UNSAVED_ANSWER, unsavedQuestion } from '@shared/unsaved';
import { invoke } from '../lib/bridge';
import { movedModelSource, useEditors, type EditorTab } from '../state/editors';
import { useModelEdits } from '../state/model-edits';
import { notifyError } from '../state/notifications';
import { useTree } from '../state/tree';
import { isNotebookPath, moveNotebooks, saveNotebook } from '../views/notebook/store';
import { moveDocuments, saveDocument } from './documents';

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

/** The tabs whose files have changes that are not on disk. */
export function unsavedTabs(tabs: readonly EditorTab[]): EditorTab[] {
  return tabs.filter((tab) => tab.dirty && tab.input.kind === 'file');
}

/** Tells the main process which files are unsaved, so closing the window asks about them. */
export function reportUnsaved(): void {
  let reported = '[]';
  useEditors.subscribe((state, previous) => {
    if (state.tabs === previous.tabs) return;
    const names = unsavedTabs(state.tabs).map((tab) => tab.title);
    const next = JSON.stringify(names);
    if (next === reported) return;
    reported = next;
    void invoke('files:unsaved', names);
  });
}

/**
 * Saves the files of `tabs`. False when one is still unsaved: it could not be written, or
 * the user kept the version another program wrote to disk.
 */
export async function saveTabs(tabs: readonly EditorTab[]): Promise<boolean> {
  try {
    for (const tab of tabs) {
      if (tab.input.kind === 'file') await saveFile(tab.input.path);
    }
  } catch (error) {
    notifyError(error);
    return false;
  }
  const saved = new Set(tabs.map((tab) => tab.id));
  return !unsavedTabs(useEditors.getState().tabs).some((tab) => saved.has(tab.id));
}

/** Asks about the unsaved files among `tabs`. True when the tabs may close. */
export async function mayClose(tabs: readonly EditorTab[]): Promise<boolean> {
  const unsaved = unsavedTabs(tabs);
  if (!unsaved.length) return true;
  const answer = await invoke('dialog:message', unsavedQuestion(unsaved.map((tab) => tab.title)));
  if (answer === UNSAVED_ANSWER.discard) return true;
  return answer === UNSAVED_ANSWER.save && saveTabs(unsaved);
}

/** Renames a file or folder. What is open from it stays open, with its unsaved changes. */
export async function renameEntry(from: string, to: string): Promise<void> {
  await invoke('fs:rename', from, to);
  // The text moves before the tabs: text whose tab is gone is dropped.
  moveDocuments(from, to);
  moveNotebooks(from, to);
  useModelEdits.getState().move((source) => movedModelSource(source, from, to));
  useEditors.getState().rename(from, to);
  useTree.getState().rename(from, to);
}

/** Closes a tab, asking whether to save first when it has unsaved changes. */
export async function requestClose(id: string): Promise<void> {
  const { tabs, close } = useEditors.getState();
  const tab = tabs.find((candidate) => candidate.id === id);
  if (tab && (await mayClose([tab]))) close(id);
}

/** Closes every tab but one, asking once about all that have unsaved changes. */
export async function requestCloseOthers(id: string): Promise<void> {
  const { tabs, closeOthers } = useEditors.getState();
  if (await mayClose(tabs.filter((tab) => tab.id !== id))) closeOthers(id);
}
