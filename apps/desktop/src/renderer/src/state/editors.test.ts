import { beforeEach, describe, expect, it, vi } from 'vitest';
import { notebookModelSource } from '@shared/models';
import { useEditors, type EditorInput } from './editors';

vi.mock('../lib/bridge', () => ({
  invoke: vi.fn(async () => []),
  subscribe: vi.fn(() => () => undefined),
  errorMessage: (error: unknown) => String(error),
}));

const open = (input: EditorInput) => useEditors.getState().open(input);
const inputs = () => useEditors.getState().tabs.map((tab) => tab.input);

beforeEach(() => useEditors.setState({ tabs: [], activeId: null }));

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
