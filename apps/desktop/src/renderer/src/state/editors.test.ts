import { beforeEach, describe, expect, it, vi } from 'vitest';
import { notebookModelSource } from '@shared/models';
import { editorId, useEditors, type EditorInput } from './editors';

vi.mock('../lib/bridge', () => ({
  invoke: vi.fn(async () => []),
  subscribe: vi.fn(() => () => undefined),
  errorMessage: (error: unknown) => String(error),
}));

const open = (input: EditorInput) => useEditors.getState().open(input);
const inputs = () => useEditors.getState().tabs.map((tab) => tab.input);

beforeEach(() => useEditors.setState({ tabs: [], activeId: null }));

describe('opening another folder', () => {
  it('closes what belongs to the old folder and keeps the rest', () => {
    open({ kind: 'file', path: '/work/old/a.py' });
    open({ kind: 'model', source: notebookModelSource('/work/old/a.py', 'Net') });
    open({ kind: 'run', source: '/work/old/runs/a' });
    open({ kind: 'diff', root: '/work/old', path: 'a.py', staged: false });
    open({ kind: 'dataset', source: '/data/elsewhere' });
    open({ kind: 'model', source: 'builtin:lenet-5' });
    useEditors.getState().activate('file:/work/old/a.py');

    useEditors.getState().leaveFolder('/work/old', '/work/new');
    expect(inputs()).toEqual([
      { kind: 'dataset', source: '/data/elsewhere' },
      { kind: 'model', source: 'builtin:lenet-5' },
    ]);
    expect(useEditors.getState().activeId).toBe('model:builtin:lenet-5');
  });

  it('keeps files the new folder also holds', () => {
    open({ kind: 'file', path: '/work/old/a.py' });
    open({ kind: 'commit', root: '/work', sha: 'abc1234' });
    useEditors.getState().leaveFolder('/work/old', '/work');
    expect(inputs()).toHaveLength(2);
    useEditors.getState().leaveFolder('/work', null);
    expect(inputs()).toHaveLength(0);
  });
});

describe('replacing what a tab shows', () => {
  const diff = (path: string, staged: boolean): EditorInput => {
    return { kind: 'diff', root: '/work', path, staged };
  };

  it('keeps the place of the tab and stays on it', () => {
    open(diff('a.py', false));
    open({ kind: 'file', path: '/work/b.py' });
    useEditors.getState().activate(editorId(diff('a.py', false)));
    useEditors.getState().replace(editorId(diff('a.py', false)), diff('a.py', true));
    expect(inputs()).toEqual([diff('a.py', true), { kind: 'file', path: '/work/b.py' }]);
    expect(useEditors.getState().activeId).toBe(editorId(diff('a.py', true)));
    expect(useEditors.getState().tabs[0]!.title).toBe('a.py (staged)');
  });

  it('goes to the tab that shows it already', () => {
    open(diff('a.py', true));
    open(diff('a.py', false));
    useEditors.getState().replace(editorId(diff('a.py', false)), diff('a.py', true));
    expect(inputs()).toEqual([diff('a.py', true)]);
    expect(useEditors.getState().activeId).toBe(editorId(diff('a.py', true)));
  });
});

describe('deleting what tabs show', () => {
  it('closes everything open from it except unsaved files', () => {
    open({ kind: 'file', path: '/work/src/a.py' });
    open({ kind: 'file', path: '/work/src/b.py' });
    open({ kind: 'model', source: notebookModelSource('/work/src/a.py', 'Net') });
    open({ kind: 'file', path: '/work/src.md' });
    useEditors.getState().setDirty('file:/work/src/b.py', true);

    useEditors.getState().closeDeleted('/work/src');
    expect(inputs()).toEqual([
      { kind: 'file', path: '/work/src/b.py' },
      { kind: 'file', path: '/work/src.md' },
    ]);
  });
});

describe('renaming what tabs show', () => {
  it('follows a folder in every kind of tab that reads from it', () => {
    open({ kind: 'file', path: 'C:\\work\\src\\model.py' });
    open({ kind: 'model', source: notebookModelSource('C:\\work\\src\\model.py', 'Net') });
    open({ kind: 'run', source: 'C:\\work\\src\\runs\\a' });
    open({ kind: 'dataset', source: 'C:\\work\\data' });
    open({ kind: 'model', source: 'builtin:lenet-5' });
    useEditors.getState().activate(useEditors.getState().tabs[1]!.id);

    useEditors.getState().rename('C:\\work\\src', 'C:\\work\\lib');
    expect(inputs()).toEqual([
      { kind: 'file', path: 'C:\\work\\lib\\model.py' },
      { kind: 'model', source: notebookModelSource('C:\\work\\lib\\model.py', 'Net') },
      { kind: 'run', source: 'C:\\work\\lib\\runs\\a' },
      { kind: 'dataset', source: 'C:\\work\\data' },
      { kind: 'model', source: 'builtin:lenet-5' },
    ]);
    expect(useEditors.getState().activeId).toBe('model:notebook:C:\\work\\lib\\model.py#Net');
  });

  it('gives a renamed file its new name', () => {
    open({ kind: 'file', path: '/work/a.txt' });
    useEditors.getState().rename('/work/a.txt', '/work/b.py');
    expect(useEditors.getState().tabs[0]).toMatchObject({ title: 'b.py', id: 'file:/work/b.py' });
    expect(useEditors.getState().activeId).toBe('file:/work/b.py');
  });
});
