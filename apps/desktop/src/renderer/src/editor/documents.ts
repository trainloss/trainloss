import type { EditorState, Text } from '@codemirror/state';
import type { EditorView } from '@codemirror/view';
import { invoke, subscribe } from '../lib/bridge';
import { basename } from '../lib/paths';
import { editorId, useEditors } from '../state/editors';
import {
  type LineEnding,
  lineEnding,
  minimalChange,
  normalizeLineEndings,
  withLineEnding,
} from './text';

/**
 * Open documents live here while their tab is open, so switching tabs keeps the undo
 * history and cursor even though the editor view itself is unmounted.
 */
interface OpenDocument {
  state: EditorState | null;
  /** The text as it was last loaded from or written to disk. */
  saved: Text | null;
  mtimeMs: number;
  ending: LineEnding;
}

const documents = new Map<string, OpenDocument>();
/** Editor views that are on screen, by path. */
const views = new Map<string, EditorView>();

export function getDocument(path: string): OpenDocument | undefined {
  return documents.get(path);
}

/** Keeps the editor's state for as long as the file is open. */
export function storeState(path: string, state: EditorState): void {
  // An editor that is unmounting because its tab closed has nothing left to keep. Stored
  // here, its unsaved text would show again when the file is opened the next time.
  const document = documents.get(path);
  if (document) document.state = state;
}

/** Records the text on disk. `diskText` is the file as read, to keep its line ending. */
export function markSaved(path: string, saved: Text, mtimeMs: number, diskText?: string): void {
  const document = documents.get(path) ?? { state: null, saved: null, mtimeMs: 0, ending: '\n' };
  document.saved = saved;
  document.mtimeMs = mtimeMs;
  if (diskText !== undefined) document.ending = lineEnding(diskText);
  documents.set(path, document);
}

export function attachView(path: string, view: EditorView): void {
  views.set(path, view);
}

export function detachView(path: string, view: EditorView): void {
  if (views.get(path) === view) views.delete(path);
}

export function isDirty(path: string): boolean {
  const document = documents.get(path);
  if (!document?.state || !document.saved) return false;
  return !document.state.doc.eq(document.saved);
}

/** True when the file on disk changed since it was loaded and differs from the editor. */
async function changedOnDisk(path: string, document: OpenDocument): Promise<boolean> {
  try {
    const file = await invoke('fs:read', path);
    return (
      file.mtimeMs !== document.mtimeMs &&
      normalizeLineEndings(file.text) !== document.saved?.toString()
    );
  } catch {
    // A file that was deleted or cannot be read is written again.
    return false;
  }
}

/** Asks before a save replaces a file another program changed. */
export async function confirmOverwrite(path: string): Promise<boolean> {
  const choice = await invoke('dialog:message', {
    message: `${basename(path)} changed on disk`,
    detail: 'Saving replaces the version on disk with the one in the editor.',
    buttons: ['Save', 'Cancel'],
    defaultId: 1,
    cancelId: 1,
  });
  return choice === 0;
}

export async function saveDocument(path: string): Promise<void> {
  const document = documents.get(path);
  if (!document?.state) return;
  if ((await changedOnDisk(path, document)) && !(await confirmOverwrite(path))) return;
  const text = document.state.doc;
  const { mtimeMs } = await invoke(
    'fs:write',
    path,
    withLineEnding(text.toString(), document.ending),
  );
  markSaved(path, text, mtimeMs);
  useEditors.getState().setDirty(editorId({ kind: 'file', path }), isDirty(path));
}

export function forgetDocument(path: string): void {
  documents.delete(path);
}

/**
 * Loads changes made outside the editor, such as by the agent or another program. A
 * document with unsaved changes keeps them; saving it then asks before overwriting.
 */
async function reloadFromDisk(path: string): Promise<void> {
  const document = documents.get(path);
  if (!document?.saved) return;
  let file;
  try {
    file = await invoke('fs:read', path);
  } catch {
    return;
  }
  const text = normalizeLineEndings(file.text);
  if (text === document.saved.toString()) {
    document.mtimeMs = file.mtimeMs;
    return;
  }
  if (isDirty(path)) return;
  const view = views.get(path);
  const state = view?.state ?? document.state;
  if (!state) return;
  const change = minimalChange(state.doc.toString(), text);
  if (change) {
    if (view) view.dispatch({ changes: change });
    else document.state = state.update({ changes: change }).state;
  }
  markSaved(path, (view?.state ?? document.state!).doc, file.mtimeMs, file.text);
  useEditors.getState().setDirty(editorId({ kind: 'file', path }), false);
}

/** Drops documents whose tabs were closed and follows changes on disk. */
export function initDocuments(): void {
  useEditors.subscribe((state, previous) => {
    if (state.tabs === previous.tabs) return;
    const open = new Set(
      state.tabs.flatMap((tab) => (tab.input.kind === 'file' ? [tab.input.path] : [])),
    );
    for (const path of documents.keys()) {
      if (!open.has(path)) documents.delete(path);
    }
  });

  subscribe('fs:changed', ({ paths }) => {
    for (const path of paths) {
      if (documents.has(path)) void reloadFromDisk(path);
    }
  });
}
