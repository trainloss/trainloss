import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { DirEntry } from '@shared/ipc';

const bridge = vi.hoisted(() => ({ invoke: vi.fn() }));
vi.mock('../../../lib/bridge', () => ({
  invoke: bridge.invoke,
  subscribe: vi.fn(),
  errorMessage: (error: unknown) => String(error),
}));

const { useLayout } = await import('../../../state/layout');
const { useTree } = await import('../../../state/tree');
const { useWorkspace } = await import('../../../state/workspace');
const { showInExplorer, whenWorkspaceIs } = await import('./showProject');

const ROOT = '/home/me/work';

const entry = (path: string, kind: DirEntry['kind']): DirEntry => ({
  name: path.slice(path.lastIndexOf('/') + 1),
  path,
  kind,
});

/** The open folder after a project was written into its new folder sample-gpt2. */
const LISTINGS: Record<string, DirEntry[]> = {
  [ROOT]: [entry(`${ROOT}/notes`, 'directory'), entry(`${ROOT}/sample-gpt2`, 'directory')],
  [`${ROOT}/sample-gpt2`]: [
    entry(`${ROOT}/sample-gpt2/src`, 'directory'),
    entry(`${ROOT}/sample-gpt2/README.md`, 'file'),
  ],
  [`${ROOT}/sample-gpt2/src`]: [entry(`${ROOT}/sample-gpt2/src/sample_gpt2`, 'directory')],
  [`${ROOT}/sample-gpt2/src/sample_gpt2`]: [
    entry(`${ROOT}/sample-gpt2/src/sample_gpt2/model.py`, 'file'),
  ],
};

beforeEach(() => {
  bridge.invoke.mockReset();
  bridge.invoke.mockImplementation(async (channel: string, dir: string) =>
    channel === 'fs:list' ? (LISTINGS[dir] ?? []) : undefined,
  );
  useTree.getState().reset();
});

describe('showing a generated project', () => {
  it('turns the side bar to the explorer with the folders open down to the package', async () => {
    useLayout.setState({ sideView: 'models', sideVisible: false });
    // A listing read before the project was written, without its folder.
    useTree.setState({ children: { [ROOT]: [entry(`${ROOT}/notes`, 'directory')] } });
    await showInExplorer(ROOT, 'sample-gpt2', 'src/sample_gpt2', 'README.md');
    expect(useLayout.getState()).toMatchObject({ sideView: 'explorer', sideVisible: true });
    const tree = useTree.getState();
    expect(tree.children[ROOT]).toEqual(LISTINGS[ROOT]);
    expect(Object.keys(tree.expanded)).toEqual([
      `${ROOT}/sample-gpt2`,
      `${ROOT}/sample-gpt2/src`,
      `${ROOT}/sample-gpt2/src/sample_gpt2`,
    ]);
    expect(tree.selected).toBe(`${ROOT}/sample-gpt2/README.md`);
  });

  it('opens the package of a project that fills the open folder', async () => {
    await showInExplorer(`${ROOT}/sample-gpt2`, '', 'src/sample_gpt2', 'src/sample_gpt2/model.py');
    const tree = useTree.getState();
    expect(Object.keys(tree.expanded)).toEqual([
      `${ROOT}/sample-gpt2/src`,
      `${ROOT}/sample-gpt2/src/sample_gpt2`,
    ]);
    expect(tree.selected).toBe(`${ROOT}/sample-gpt2/src/sample_gpt2/model.py`);
  });

  it('waits until the project is the open folder, and gives up after a while', async () => {
    useWorkspace.setState({ workspace: { root: ROOT, name: 'work' } });
    const opened = whenWorkspaceIs(`${ROOT}/sample-gpt2`);
    useWorkspace.setState({ workspace: { root: `${ROOT}/sample-gpt2`, name: 'sample-gpt2' } });
    await expect(opened).resolves.toBe(true);
    await expect(whenWorkspaceIs(`${ROOT}/sample-gpt2`)).resolves.toBe(true);
    await expect(whenWorkspaceIs(`${ROOT}/elsewhere`, 10)).resolves.toBe(false);
  });
});
