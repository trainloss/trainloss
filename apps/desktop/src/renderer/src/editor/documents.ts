import type { EditorState, Text } from '@codemirror/state';
import { invoke } from '../lib/bridge';
import { editorId, useEditors } from '../state/editors';
import { type LineEnding, lineEnding, withLineEnding } from './text';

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

export function getDocument(path: string): OpenDocument | undefined {
  return documents.get(path);
}

export function storeState(path: string, state: EditorState): void {
  const document = documents.get(path);
  if (document) document.state = state;
  else documents.set(path, { state, saved: null, mtimeMs: 0, ending: '\n' });
}

/** Records the text on disk. `diskText` is the file as read, to keep its line ending. */
export function markSaved(path: string, saved: Text, mtimeMs: number, diskText?: string): void {
  const document = documents.get(path) ?? { state: null, saved: null, mtimeMs: 0, ending: '\n' };
  document.saved = saved;
  document.mtimeMs = mtimeMs;
  if (diskText !== undefined) document.ending = lineEnding(diskText);
  documents.set(path, document);
}

export function isDirty(path: string): boolean {
  const document = documents.get(path);
  if (!document?.state || !document.saved) return false;
  return !document.state.doc.eq(document.saved);
}

export async function saveDocument(path: string): Promise<void> {
  const document = documents.get(path);
  if (!document?.state) return;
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

/** Drops documents whose tabs were closed. */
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
}
