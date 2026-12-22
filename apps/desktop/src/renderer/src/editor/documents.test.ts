import { EditorState } from '@codemirror/state';
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { useEditors } from '../state/editors';
import {
  getDocument,
  initDocuments,
  isDirty,
  moveDocuments,
  openDocument,
  storeState,
} from './documents';

vi.mock('../lib/bridge', () => ({
  invoke: vi.fn(),
  subscribe: vi.fn(() => () => undefined),
  errorMessage: (error: unknown) => String(error),
}));

/** Opens a file the way the editor does, then types `edit` at its start. */
function openAndType(path: string, saved: string, edit: string): EditorState {
  useEditors.getState().open({ kind: 'file', path });
  const loaded = EditorState.create({ doc: saved });
  openDocument(path, loaded, { text: saved, mtimeMs: 1, encoding: 'utf-8' }, 'Plain text');
  const typed = loaded.update({ changes: { from: 0, insert: edit } }).state;
  storeState(path, typed);
  useEditors.getState().setDirty(`file:${path}`, isDirty(path));
  return typed;
}

beforeAll(() => initDocuments());
beforeEach(() => useEditors.setState({ tabs: [], activeId: null }));

describe('open documents', () => {
  it('forgets unsaved text when the tab closes', () => {
    const typed = openAndType('/work/a.py', 'x = 1\n', 'unsaved ');
    expect(isDirty('/work/a.py')).toBe(true);
    useEditors.getState().close('file:/work/a.py');
    // The editor view unmounts after the tab is gone and hands over its last state.
    storeState('/work/a.py', typed);
    expect(getDocument('/work/a.py')).toBeUndefined();
  });

  it('keeps unsaved text when a file or its folder is renamed', () => {
    openAndType('/work/old/a.py', 'x = 1\n', 'one ');
    openAndType('/work/older.py', 'y = 2\n', 'two ');
    moveDocuments('/work/old', '/work/new');
    useEditors.getState().rename('/work/old', '/work/new');

    expect(getDocument('/work/new/a.py')?.state.doc.toString()).toBe('one x = 1\n');
    expect(isDirty('/work/new/a.py')).toBe(true);
    expect(getDocument('/work/old/a.py')).toBeUndefined();
    expect(getDocument('/work/older.py')?.state.doc.toString()).toBe('two y = 2\n');
    expect(useEditors.getState().tabs.map((tab) => [tab.id, tab.title, tab.dirty])).toEqual([
      ['file:/work/new/a.py', 'a.py', true],
      ['file:/work/older.py', 'older.py', true],
    ]);
  });
});
