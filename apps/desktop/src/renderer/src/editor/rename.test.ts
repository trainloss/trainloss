import { EditorState } from '@codemirror/state';
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { useEditors } from '../state/editors';
import { editSource, initNotebooks, loadNotebook, useNotebooks } from '../views/notebook/store';
import { renameEntry } from './actions';
import { getDocument, initDocuments, isDirty, openDocument, storeState } from './documents';

const NOTEBOOK = JSON.stringify({
  nbformat: 4,
  nbformat_minor: 5,
  metadata: {},
  cells: [
    { id: 'c0', cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: 'x' },
  ],
});

vi.mock('../lib/bridge', () => ({
  invoke: async (channel: string, path: string) =>
    channel === 'fs:read' ? { path, text: NOTEBOOK, encoding: 'utf-8', size: 1, mtimeMs: 1 } : [],
  subscribe: () => () => undefined,
  errorMessage: (error: unknown) => String(error),
}));

beforeAll(() => {
  initDocuments();
  initNotebooks();
});

describe('renaming a folder with unsaved files open from it', () => {
  it('keeps the text of files and the cells of notebooks', async () => {
    const { open } = useEditors.getState();
    open({ kind: 'file', path: '/work/old/a.py' });
    const loaded = EditorState.create({ doc: 'a = 1\n' });
    openDocument('/work/old/a.py', loaded, { text: 'a = 1\n', mtimeMs: 1, encoding: 'utf-8' }, '');
    storeState('/work/old/a.py', loaded.update({ changes: { from: 0, insert: 'NEW ' } }).state);
    useEditors.getState().setDirty('file:/work/old/a.py', true);

    open({ kind: 'file', path: '/work/old/b.ipynb' });
    await loadNotebook('/work/old/b.ipynb');
    const cell = useNotebooks.getState().open['/work/old/b.ipynb']!.notebook.cells[0]!;
    editSource('/work/old/b.ipynb', cell.key, 'x + 41');

    await renameEntry('/work/old', '/work/new');

    expect(getDocument('/work/new/a.py')?.state.doc.toString()).toBe('NEW a = 1\n');
    expect(isDirty('/work/new/a.py')).toBe(true);
    const moved = useNotebooks.getState().open;
    expect(Object.keys(moved)).toEqual(['/work/new/b.ipynb']);
    expect(moved['/work/new/b.ipynb']?.notebook.cells[0]?.source).toBe('x + 41');
    expect(useEditors.getState().tabs.map((tab) => [tab.id, tab.dirty])).toEqual([
      ['file:/work/new/a.py', true],
      ['file:/work/new/b.ipynb', true],
    ]);
  });
});
