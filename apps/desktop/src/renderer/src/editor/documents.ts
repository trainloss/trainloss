import type { EditorState, StateEffect, Text } from '@codemirror/state';
import type { EditorView } from '@codemirror/view';
import type { FileContent, TextEncoding } from '@shared/ipc';
import { invoke, subscribe } from '../lib/bridge';
import { basename, isWithin, movedPath } from '../lib/paths';
import { editorId, useEditors } from '../state/editors';
import { notify } from '../state/notifications';
import { ENCODING_NAMES, useStatus } from '../state/status';
import {
  type LineEnding,
  lineEnding,
  minimalChange,
  normalizeLineEndings,
  withLineEnding,
} from './text';

/**
 * Open documents live here while their tab is open, so switching tabs keeps the undo
 * history, the cursor and the place even though the editor view itself is unmounted.
 */
interface OpenDocument {
  state: EditorState;
  /** Scrolls a new view to where the last one was. */
  scroll: StateEffect<unknown> | null;
  /** The text as it was last loaded from or written to disk. */
  saved: Text;
  mtimeMs: number;
  ending: LineEnding;
  encoding: TextEncoding;
  /** The language the state was made for; a rename can change it. */
  language: string;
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

/** Keeps where the editor of an open file is scrolled to, for the next time it is shown. */
export function storeScroll(path: string): void {
  const document = documents.get(path);
  const view = views.get(path);
  if (document && view) document.scroll = view.scrollSnapshot();
}

/** Starts keeping a file that was just read, with the editor state made for it. */
export function openDocument(
  path: string,
  state: EditorState,
  file: Pick<FileContent, 'text' | 'mtimeMs' | 'encoding'>,
  language: string,
): void {
  documents.set(path, {
    state,
    scroll: null,
    saved: state.doc,
    mtimeMs: file.mtimeMs,
    ending: lineEnding(file.text),
    encoding: file.encoding,
    language,
  });
}

/** Records the text on disk. `diskText` is the file as read, to keep its line ending. */
function markSaved(document: OpenDocument, saved: Text, mtimeMs: number, diskText?: string): void {
  document.saved = saved;
  document.mtimeMs = mtimeMs;
  if (diskText !== undefined) document.ending = lineEnding(diskText);
}

/** Keeps open files, with their unsaved text and undo history, when they are renamed. */
export function moveDocuments(from: string, to: string): void {
  for (const [path, document] of [...documents]) {
    const moved = movedPath(path, from, to);
    if (moved === path) continue;
    documents.delete(path);
    documents.set(moved, document);
  }
}

export function attachView(path: string, view: EditorView): void {
  views.set(path, view);
}

export function detachView(path: string, view: EditorView): void {
  if (views.get(path) === view) views.delete(path);
}

export function isDirty(path: string): boolean {
  const document = documents.get(path);
  return document ? !document.state.doc.eq(document.saved) : false;
}

/** True when the file on disk changed since it was loaded and differs from the editor. */
async function changedOnDisk(path: string, document: OpenDocument): Promise<boolean> {
  try {
    const file = await invoke('fs:read', path);
    return (
      file.mtimeMs !== document.mtimeMs &&
      normalizeLineEndings(file.text) !== document.saved.toString()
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
  if (!document) return;
  if ((await changedOnDisk(path, document)) && !(await confirmOverwrite(path))) return;
  const text = document.state.doc;
  const { mtimeMs, encoding } = await invoke(
    'fs:write',
    path,
    withLineEnding(text.toString(), document.ending),
    document.encoding,
  );
  if (encoding !== document.encoding) {
    notify(
      `${basename(path)} is now UTF-8. It has characters that ${ENCODING_NAMES[document.encoding]} does not.`,
    );
    document.encoding = encoding;
    if (views.has(path)) useStatus.setState({ encoding });
  }
  markSaved(document, text, mtimeMs);
  useEditors.getState().setDirty(editorId({ kind: 'file', path }), isDirty(path));
}

/**
 * Loads changes made outside the editor, such as by the agent or another program. A
 * document with unsaved changes keeps them; saving it then asks before overwriting.
 */
async function reloadFromDisk(path: string): Promise<void> {
  const document = documents.get(path);
  if (!document) return;
  let file;
  try {
    file = await invoke('fs:read', path);
  } catch {
    return;
  }
  const text = normalizeLineEndings(file.text);
  if (text === document.saved.toString()) {
    document.mtimeMs = file.mtimeMs;
    document.encoding = file.encoding;
    return;
  }
  if (isDirty(path)) return;
  const view = views.get(path);
  const state = view?.state ?? document.state;
  const change = minimalChange(state.doc.toString(), text);
  if (change) {
    if (view) view.dispatch({ changes: change });
    else document.state = state.update({ changes: change }).state;
  }
  markSaved(document, (view?.state ?? document.state).doc, file.mtimeMs, file.text);
  document.encoding = file.encoding;
  useEditors.getState().setDirty(editorId({ kind: 'file', path }), false);
}

/** Marks the tabs of files that are gone from disk, and clears the mark when they are back. */
async function checkMissing(changed: string[]): Promise<void> {
  const files = useEditors
    .getState()
    .tabs.flatMap((tab) =>
      tab.input.kind === 'file' ? [{ id: tab.id, path: tab.input.path }] : [],
    )
    .filter(({ path }) => changed.some((dir) => isWithin(dir, path)));
  if (!files.length) return;
  const found = await invoke(
    'fs:exists',
    files.map(({ path }) => path),
  );
  files.forEach(({ id }, index) => useEditors.getState().setMissing(id, !found[index]));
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
    void checkMissing(paths);
  });
}
