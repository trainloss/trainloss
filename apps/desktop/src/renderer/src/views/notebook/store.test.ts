import { beforeEach, describe, expect, it, vi } from 'vitest';
import { deleteCell, loadNotebook, moveCell, restoreCell, useNotebooks } from './store';

const file = vi.hoisted(() => ({ text: '' }));
vi.mock('../../lib/bridge', () => ({
  invoke: async (_channel: string, path: string) => ({ path, text: file.text, mtimeMs: 1 }),
  subscribe: () => () => undefined,
  errorMessage: (error: unknown) => String(error),
}));

const PATH = '/work/a.ipynb';

function cell(source: string) {
  return {
    id: source,
    cell_type: 'code',
    metadata: {},
    execution_count: 3,
    outputs: [{ output_type: 'stream', name: 'stdout', text: [`ran ${source}\n`] }],
    source: [source],
  };
}

const open = () => useNotebooks.getState().open[PATH]!;
const sources = () => open().notebook.cells.map((entry) => entry.source);
const keyOf = (source: string) =>
  open().notebook.cells.find((entry) => entry.source === source)!.key;

beforeEach(async () => {
  useNotebooks.setState({ open: {}, errors: {} });
  file.text = JSON.stringify({
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {},
    cells: ['a', 'b', 'c', 'd'].map(cell),
  });
  await loadNotebook(PATH);
});

describe('restoring deleted cells', () => {
  it('brings cells back to their places with their outputs, the latest first', () => {
    const before = open().notebook.cells;
    for (const source of ['a', 'c', 'd']) deleteCell(PATH, keyOf(source));
    expect(sources()).toEqual(['b']);
    restoreCell(PATH);
    expect(sources()).toEqual(['b', 'd']);
    restoreCell(PATH);
    restoreCell(PATH);
    expect(open().notebook.cells).toEqual(before);
    expect(open().selected).toBe(before[0]!.key);
    expect(restoreCell(PATH)).toBeNull();
  });

  it('follows the cell it came after when that one has moved', () => {
    deleteCell(PATH, keyOf('b'));
    moveCell(PATH, keyOf('a'), 1);
    expect(sources()).toEqual(['c', 'a', 'd']);
    restoreCell(PATH);
    expect(sources()).toEqual(['c', 'a', 'b', 'd']);
  });

  it('counts as a change to the notebook', () => {
    const { version } = open();
    deleteCell(PATH, keyOf('b'));
    restoreCell(PATH);
    expect(open().version).toBe(version + 2);
  });
});
