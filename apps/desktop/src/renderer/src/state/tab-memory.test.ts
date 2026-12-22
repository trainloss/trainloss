import { beforeEach, describe, expect, it, vi } from 'vitest';
import { useEditors } from './editors';
import { recall, remember } from './tab-memory';

vi.mock('../lib/bridge', () => ({
  invoke: vi.fn(async () => []),
  subscribe: vi.fn(() => () => undefined),
  errorMessage: (error: unknown) => String(error),
}));

const A = 'file:/work/a.pdf';

beforeEach(() => {
  useEditors.setState({ tabs: [], activeId: null });
  useEditors.getState().open({ kind: 'file', path: '/work/a.pdf' });
});

describe('the memory of a tab', () => {
  it('lasts while the tab is open, whichever tab is shown', () => {
    remember(A, 'zoom', 150);
    useEditors.getState().open({ kind: 'file', path: '/work/b.py' });
    expect(recall(A, 'zoom')).toEqual({ value: 150 });
    expect(recall('file:/work/b.py', 'zoom')).toBeNull();
  });

  it('goes when the tab closes', () => {
    remember(A, 'zoom', 150);
    useEditors.getState().close(A);
    // A view that is unmounting has nothing left to write to.
    remember(A, 'zoom', 200);
    useEditors.getState().open({ kind: 'file', path: '/work/a.pdf' });
    expect(recall(A, 'zoom')).toBeNull();
  });

  it('follows a renamed file', () => {
    remember(A, 'zoom', 150);
    useEditors.getState().rename('/work', '/moved');
    expect(recall('file:/moved/a.pdf', 'zoom')).toEqual({ value: 150 });
    expect(recall(A, 'zoom')).toBeNull();
  });
});
