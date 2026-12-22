import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { MessageBoxSpec } from '@shared/ipc';
import { UNSAVED_ANSWER } from '@shared/unsaved';
import { useEditors } from '../state/editors';
import { requestClose, requestCloseOthers } from './actions';

const asked: MessageBoxSpec[] = [];
let answer: number = UNSAVED_ANSWER.cancel;

vi.mock('../lib/bridge', () => ({
  invoke: async (channel: string, spec: MessageBoxSpec) => {
    if (channel !== 'dialog:message') throw new Error(`Not expected: ${channel}`);
    asked.push(spec);
    return answer;
  },
  subscribe: () => () => undefined,
  errorMessage: (error: unknown) => String(error),
}));

const saved = vi.hoisted(() => ({ paths: [] as string[], refuse: false }));
vi.mock('./documents', () => ({
  saveDocument: async (path: string) => {
    if (saved.refuse) return;
    saved.paths.push(path);
    const { useEditors: editors } = await import('../state/editors');
    editors.getState().setDirty(`file:${path}`, false);
  },
  confirmOverwrite: vi.fn(),
}));

const titles = () => useEditors.getState().tabs.map((tab) => tab.title);

beforeEach(() => {
  asked.length = 0;
  saved.paths = [];
  saved.refuse = false;
  useEditors.setState({ tabs: [], activeId: null });
  for (const name of ['a.py', 'b.py', 'c.py']) {
    useEditors.getState().open({ kind: 'file', path: `/work/${name}` });
  }
});

describe('closing tabs', () => {
  it('asks nothing when everything is saved', async () => {
    await requestCloseOthers('file:/work/a.py');
    expect(asked).toHaveLength(0);
    expect(titles()).toEqual(['a.py']);
  });

  it('asks once about every other unsaved file', async () => {
    useEditors.getState().setDirty('file:/work/a.py', true);
    useEditors.getState().setDirty('file:/work/b.py', true);
    useEditors.getState().setDirty('file:/work/c.py', true);
    answer = UNSAVED_ANSWER.cancel;
    await requestCloseOthers('file:/work/a.py');
    expect(asked.map((spec) => spec.message)).toEqual(['Save changes to 2 files?']);
    expect(titles()).toEqual(['a.py', 'b.py', 'c.py']);

    answer = UNSAVED_ANSWER.save;
    await requestCloseOthers('file:/work/a.py');
    expect(saved.paths).toEqual(['/work/b.py', '/work/c.py']);
    expect(titles()).toEqual(['a.py']);
  });

  it('keeps a tab open when its file was not saved after all', async () => {
    useEditors.getState().setDirty('file:/work/b.py', true);
    answer = UNSAVED_ANSWER.save;
    saved.refuse = true;
    await requestClose('file:/work/b.py');
    expect(titles()).toEqual(['a.py', 'b.py', 'c.py']);
  });

  it('closes without saving when told to', async () => {
    useEditors.getState().setDirty('file:/work/b.py', true);
    answer = UNSAVED_ANSWER.discard;
    await requestClose('file:/work/b.py');
    expect(saved.paths).toEqual([]);
    expect(titles()).toEqual(['a.py', 'c.py']);
  });
});
