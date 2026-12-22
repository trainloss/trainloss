import { EditorState } from '@codemirror/state';
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { useEditors } from '../state/editors';
import { getDocument, initDocuments, isDirty, markSaved, storeState } from './documents';

vi.mock('../lib/bridge', () => ({
  invoke: vi.fn(),
  subscribe: vi.fn(() => () => undefined),
  errorMessage: (error: unknown) => String(error),
}));

/** Opens a file the way the editor does, then types `edit` at its start. */
function openAndType(path: string, saved: string, edit: string): EditorState {
  useEditors.getState().open({ kind: 'file', path });
  const loaded = EditorState.create({ doc: saved });
  markSaved(path, loaded.doc, 1, saved);
  storeState(path, loaded);
  const typed = loaded.update({ changes: { from: 0, insert: edit } }).state;
  storeState(path, typed);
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
});
