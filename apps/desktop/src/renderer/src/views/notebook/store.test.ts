import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  answerQuestion,
  deleteCell,
  initNotebooks,
  loadNotebook,
  moveCell,
  restoreCell,
  runCells,
  useNotebooks,
} from './store';

const file = vi.hoisted(() => ({ text: '' }));
/** Calls to the engine, and the way to send its notifications. */
const engine = vi.hoisted(() => ({
  calls: [] as [string, unknown][],
  notify: (_message: { method: string; params: unknown }): void => undefined,
}));
vi.mock('../../lib/bridge', () => ({
  invoke: async (channel: string, path: string, params: unknown) => {
    if (channel !== 'engine:call') return { path, text: file.text, mtimeMs: 1 };
    engine.calls.push([path, params]);
    return { ok: true, value: path === 'notebook.start' ? { kernel: 'k', python: '3.13' } : null };
  },
  subscribe: (channel: string, listener: typeof engine.notify) => {
    if (channel === 'engine:notification') engine.notify = listener;
    return () => undefined;
  },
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

describe('a cell that asks for input', () => {
  const ask = async (more: Record<string, unknown>) => {
    const cell = keyOf('a');
    await runCells(PATH, [cell]);
    engine.notify({ method: 'notebook.input', params: { kernel: 'k', cell, ...more } });
    return cell;
  };
  const text = () => open().notebook.cells[0]!.outputs;

  beforeAll(() => initNotebooks());

  it('keeps the question and its answer in the output', async () => {
    const cell = await ask({ prompt: 'Name? ', password: false });
    expect(open().question).toEqual({ cell, prompt: 'Name? ', password: false });
    await answerQuestion(PATH, 'Ada');
    expect(engine.calls.at(-1)).toEqual(['notebook.answer', { kernel: 'k', text: 'Ada' }]);
    expect(text()).toEqual([{ output_type: 'stream', name: 'stdout', text: 'Name? Ada\n' }]);
    expect(open().question).toBeNull();
  });

  it('never writes a password down', async () => {
    await ask({ prompt: 'Token: ', password: true });
    await answerQuestion(PATH, 'secret');
    expect(JSON.stringify(text())).not.toContain('secret');
  });

  it('drops the question when the cell ends without an answer', async () => {
    const cell = await ask({ prompt: 'Name? ', password: false });
    engine.notify({ method: 'notebook.cell', params: { kernel: 'k', cell, state: 'done' } });
    expect(open().question).toBeNull();
  });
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
