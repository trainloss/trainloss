import { create } from 'zustand';
import { errorMessage, invoke, subscribe } from '../../lib/bridge';
import { dirname, movedPath } from '../../lib/paths';
import { confirmOverwrite } from '../../editor/documents';
import { editorId, useEditors } from '../../state/editors';
import { callEngine, missingPackagesOf, useEngine } from '../../state/engine';
import { notifyError } from '../../state/notifications';
import {
  appendOutput,
  newCell,
  parseNotebook,
  readOutput,
  serializeNotebook,
  type Cell,
  type CellType,
  type Notebook,
  type Output,
} from './nbformat';

export type KernelStatus = 'off' | 'starting' | 'idle' | 'restarting';

export interface KernelState {
  id: string | null;
  status: KernelStatus;
  python: string | null;
  error: { message: string; missingPackages: string[] } | null;
}

export interface OpenNotebook {
  notebook: Notebook;
  /** Counts changes; the notebook is dirty while it differs from `savedVersion`. */
  version: number;
  savedVersion: number;
  /** The file as last read or written, to tell changes made by other programs. */
  diskText: string;
  kernel: KernelState;
  /** Cells sent to the kernel that have not finished, by cell key. */
  running: Record<string, 'queued' | 'running'>;
  /** What a running cell asked with `input()`, until it is answered or the cell ends. */
  question: Question | null;
  selected: string | null;
  /** Markdown cells shown as source. */
  editing: Record<string, true>;
  /** Cells whose outputs clear when their next output arrives. */
  clearPending: Record<string, true>;
  /** Deleted cells that can come back, the latest last. */
  deleted: DeletedCell[];
}

export interface Question {
  cell: string;
  prompt: string;
  /** Asked with `getpass()`: what is typed stays hidden. */
  password: boolean;
}

interface DeletedCell {
  cell: Cell;
  /** The cell it followed, or null for the first; `index` serves once that one is gone too. */
  after: string | null;
  index: number;
}

interface NotebooksState {
  open: Record<string, OpenNotebook>;
  errors: Record<string, string>;
}

export const useNotebooks = create<NotebooksState>()(() => ({ open: {}, errors: {} }));

/** Deleted cells kept for each notebook, outputs and all. */
const MAX_DELETED = 50;
const NO_KERNEL: KernelState = { id: null, status: 'off', python: null, error: null };
const loading = new Map<string, Promise<void>>();
const starting = new Map<string, Promise<string | null>>();

export function isNotebookPath(path: string): boolean {
  return path.toLowerCase().endsWith('.ipynb');
}

/** Where notebooks renamed while open went, so work under way on the old path still lands. */
const renamed = new Map<string, string>();

function livePath(path: string): string {
  let live = path;
  for (let next = renamed.get(live); next !== undefined; next = renamed.get(live)) live = next;
  return live;
}

function current(path: string): OpenNotebook | undefined {
  return useNotebooks.getState().open[livePath(path)];
}

function update(path: string, change: (notebook: OpenNotebook) => Partial<OpenNotebook>): void {
  const live = livePath(path);
  useNotebooks.setState((state) => {
    const existing = state.open[live];
    if (!existing) return state;
    return { open: { ...state.open, [live]: { ...existing, ...change(existing) } } };
  });
}

/** Keeps open notebooks, with their unsaved cells and kernels, when they are renamed. */
export function moveNotebooks(from: string, to: string): void {
  const move = <T>(entries: Record<string, T>) =>
    Object.fromEntries(
      Object.entries(entries).map(([path, value]) => [movedPath(path, from, to), value]),
    );
  for (const path of Object.keys(useNotebooks.getState().open)) {
    const moved = movedPath(path, from, to);
    if (moved === path) continue;
    // A path a notebook lives at leads nowhere else, so a chain of renames always ends.
    renamed.delete(moved);
    renamed.set(path, moved);
  }
  useNotebooks.setState((state) => ({ open: move(state.open), errors: move(state.errors) }));
}

/** Replaces cells, counting the change towards the dirty state. */
function changeCells(
  path: string,
  change: (cells: Cell[], notebook: OpenNotebook) => Cell[],
): void {
  update(path, (open) => ({
    notebook: { ...open.notebook, cells: change(open.notebook.cells, open) },
    version: open.version + 1,
  }));
}

function changeCell(path: string, key: string, change: (cell: Cell) => Cell): void {
  changeCells(path, (cells) => cells.map((cell) => (cell.key === key ? change(cell) : cell)));
}

export function loadNotebook(path: string): Promise<void> {
  if (useNotebooks.getState().open[path]) return Promise.resolve();
  // A new file where a renamed notebook used to be is a notebook of its own.
  renamed.delete(path);
  let pending = loading.get(path);
  if (!pending) {
    pending = invoke('fs:read', path)
      .then((file) => {
        const notebook = parseNotebook(file.text);
        const first = notebook.cells[0]?.key ?? null;
        useNotebooks.setState((state) => ({
          open: {
            ...state.open,
            [path]: {
              notebook,
              version: 0,
              savedVersion: 0,
              diskText: file.text,
              kernel: NO_KERNEL,
              running: {},
              question: null,
              selected: first,
              editing: {},
              clearPending: {},
              deleted: [],
            },
          },
        }));
      })
      .catch((error: unknown) => {
        useNotebooks.setState((state) => ({
          errors: { ...state.errors, [path]: errorMessage(error) },
        }));
      })
      .finally(() => loading.delete(path));
    loading.set(path, pending);
  }
  return pending;
}

export async function saveNotebook(path: string): Promise<void> {
  const open = current(path);
  if (!open) return;
  const onDisk = await invoke('fs:read', path).then(
    (file) => file.text,
    () => null,
  );
  if (onDisk !== null && onDisk !== open.diskText && !(await confirmOverwrite(path))) return;
  const latest = current(path) ?? open;
  const version = latest.version;
  const text = serializeNotebook(latest.notebook);
  await invoke('fs:write', path, text, 'utf-8');
  update(path, () => ({ savedVersion: version, diskText: text }));
}

/** Loads a notebook changed by another program, unless it has unsaved changes. */
async function reloadNotebook(path: string): Promise<void> {
  const open = current(path);
  if (!open || open.version !== open.savedVersion) return;
  let text: string;
  let notebook: Notebook;
  try {
    text = (await invoke('fs:read', path)).text;
    if (text === current(path)?.diskText) return;
    notebook = parseNotebook(text);
  } catch {
    // Deleted, or caught halfway through being written; a later change reloads it.
    return;
  }
  update(path, (latest) => {
    if (latest.version !== latest.savedVersion) return {};
    const keys = new Set(notebook.cells.map((cell) => cell.key));
    return {
      notebook,
      diskText: text,
      selected:
        latest.selected && keys.has(latest.selected)
          ? latest.selected
          : (notebook.cells[0]?.key ?? null),
      editing: {},
      clearPending: {},
    };
  });
}

export function editSource(path: string, key: string, source: string): void {
  changeCell(path, key, (cell) => ({ ...cell, source }));
}

export function selectCell(path: string, key: string | null): void {
  if (current(path)?.selected !== key) update(path, () => ({ selected: key }));
}

export function setEditing(path: string, key: string, editing: boolean): void {
  update(path, (open) => {
    const next = { ...open.editing };
    if (editing) next[key] = true;
    else delete next[key];
    return { editing: next };
  });
}

/** Adds a cell after `after`, or at the end. Returns its key. */
export function insertCell(path: string, type: CellType, after: string | null): string | null {
  const open = current(path);
  if (!open) return null;
  const cell = newCell(type, open.notebook.nbformatMinor);
  changeCells(path, (cells) => {
    const index = after === null ? cells.length : cells.findIndex((c) => c.key === after) + 1;
    return [...cells.slice(0, index), cell, ...cells.slice(index)];
  });
  update(path, (state) => ({
    selected: cell.key,
    editing: type === 'code' ? state.editing : { ...state.editing, [cell.key]: true },
  }));
  return cell.key;
}

export function deleteCell(path: string, key: string): void {
  const open = current(path);
  if (!open || open.running[key]) return;
  const cells = open.notebook.cells;
  const index = cells.findIndex((cell) => cell.key === key);
  if (index === -1) return;
  const neighbour = cells[index + 1] ?? cells[index - 1] ?? null;
  const removed = { cell: cells[index]!, after: cells[index - 1]?.key ?? null, index };
  changeCells(path, (list) => list.filter((cell) => cell.key !== key));
  update(path, ({ deleted }) => ({
    selected: neighbour?.key ?? null,
    deleted: [...deleted, removed].slice(-MAX_DELETED),
  }));
}

/** Puts the last deleted cell back where it was. Returns its key. */
export function restoreCell(path: string): string | null {
  const last = current(path)?.deleted.at(-1);
  if (!last) return null;
  const { cell, after, index } = last;
  changeCells(path, (cells) => {
    const before = after === null ? -1 : cells.findIndex((entry) => entry.key === after);
    const at = after !== null && before === -1 ? Math.min(index, cells.length) : before + 1;
    return [...cells.slice(0, at), cell, ...cells.slice(at)];
  });
  update(path, ({ deleted }) => ({ selected: cell.key, deleted: deleted.slice(0, -1) }));
  return cell.key;
}

export function moveCell(path: string, key: string, offset: -1 | 1): void {
  changeCells(path, (cells) => {
    const index = cells.findIndex((cell) => cell.key === key);
    const target = index + offset;
    if (index === -1 || target < 0 || target >= cells.length) return cells;
    const next = [...cells];
    [next[index], next[target]] = [next[target]!, next[index]!];
    return next;
  });
}

export function setCellType(path: string, key: string, type: CellType): void {
  if (current(path)?.running[key]) return;
  changeCell(path, key, (cell) =>
    cell.type === type ? cell : { ...cell, type, outputs: [], executionCount: null },
  );
  if (type !== 'code') setEditing(path, key, true);
}

export function clearOutputs(path: string, key?: string): void {
  changeCells(path, (cells) =>
    cells.map((cell) =>
      (key === undefined || cell.key === key) && cell.type === 'code' && cell.outputs.length
        ? { ...cell, outputs: [] }
        : cell,
    ),
  );
}

function failure(error: unknown): KernelState['error'] {
  return { message: errorMessage(error), missingPackages: missingPackagesOf(error) };
}

function ensureKernel(path: string): Promise<string | null> {
  const open = current(path);
  if (!open) return Promise.resolve(null);
  if (open.kernel.id) return Promise.resolve(open.kernel.id);
  let pending = starting.get(path);
  if (!pending) {
    update(path, () => ({ kernel: { ...NO_KERNEL, status: 'starting' } }));
    pending = callEngine<{ kernel: string; python: string }>('notebook.start', {
      cwd: dirname(path),
    })
      .then(({ kernel, python }) => {
        if (!current(path)) {
          void callEngine('notebook.shutdown', { kernel }).catch(() => undefined);
          return null;
        }
        update(path, () => ({ kernel: { id: kernel, status: 'idle', python, error: null } }));
        return kernel;
      })
      .catch((error: unknown) => {
        update(path, () => ({ kernel: { ...NO_KERNEL, error: failure(error) } }));
        return null;
      })
      .finally(() => starting.delete(path));
    starting.set(path, pending);
  }
  return pending;
}

function finish(path: string, keys: string[]): void {
  update(path, (open) => {
    const running = { ...open.running };
    const clearPending = { ...open.clearPending };
    for (const key of keys) {
      delete running[key];
      delete clearPending[key];
    }
    const answered = open.question && keys.includes(open.question.cell);
    return { running, clearPending, question: answered ? null : open.question };
  });
}

/** What every cell goes back to when the kernel restarts or stops. */
const AT_REST = { running: {}, clearPending: {}, question: null };

/** Runs code cells in order. Markdown cells leave source view. */
export async function runCells(path: string, keys: string[]): Promise<void> {
  const open = current(path);
  if (!open) return;
  const cells = keys
    .map((key) => open.notebook.cells.find((cell) => cell.key === key))
    .filter((cell): cell is Cell => cell !== undefined);
  for (const cell of cells) {
    if (cell.type === 'markdown' && cell.source.trim()) setEditing(path, cell.key, false);
  }
  const code = cells.filter(
    (cell) => cell.type === 'code' && cell.source.trim() && !open.running[cell.key],
  );
  if (!code.length) return;
  const queued = code.map((cell) => cell.key);
  changeCells(path, (list) =>
    list.map((cell) =>
      queued.includes(cell.key) ? { ...cell, outputs: [], executionCount: null } : cell,
    ),
  );
  update(path, (state) => ({
    running: { ...state.running, ...Object.fromEntries(queued.map((key) => [key, 'queued'])) },
  }));

  const kernel = await ensureKernel(path);
  if (!kernel) {
    finish(path, queued);
    return;
  }
  for (const cell of code) {
    // Sent one at a time so the kernel receives them in order.
    try {
      await callEngine('notebook.execute', { kernel, cell: cell.key, code: cell.source });
    } catch (error) {
      finish(path, queued.slice(queued.indexOf(cell.key)));
      notifyError(error);
      return;
    }
  }
}

export function runAll(path: string): Promise<void> {
  const open = current(path);
  return open
    ? runCells(
        path,
        open.notebook.cells.map((cell) => cell.key),
      )
    : Promise.resolve();
}

export async function interruptKernel(path: string): Promise<void> {
  const kernel = current(path)?.kernel.id;
  if (!kernel) return;
  await callEngine('notebook.interrupt', { kernel }).catch(notifyError);
}

export async function restartKernel(path: string): Promise<void> {
  const open = current(path);
  const kernel = open?.kernel.id;
  if (!open || !kernel) return;
  update(path, (state) => ({ kernel: { ...state.kernel, status: 'restarting' } }));
  try {
    await callEngine('notebook.restart', { kernel });
    update(path, (state) => ({ kernel: { ...state.kernel, status: 'idle' }, ...AT_REST }));
  } catch (error) {
    update(path, () => ({ kernel: { ...NO_KERNEL, error: failure(error) }, ...AT_REST }));
  }
}

/** Answers what a cell asked. The question and the answer stay in its output, as in Jupyter. */
export async function answerQuestion(path: string, text: string): Promise<void> {
  const open = current(path);
  const kernel = open?.kernel.id;
  if (!open?.question || !kernel) return;
  const { cell: key, prompt, password } = open.question;
  const line = `${prompt}${password ? '········' : text}\n`;
  update(path, () => ({ question: null }));
  changeCell(path, key, (cell) => ({
    ...cell,
    outputs: appendOutput(cell.outputs, { output_type: 'stream', name: 'stdout', text: line }),
  }));
  await callEngine('notebook.answer', { kernel, text }).catch(notifyError);
}

function shutdownKernel(kernel: string | null): void {
  if (kernel) void callEngine('notebook.shutdown', { kernel }).catch(() => undefined);
}

function pathOfKernel(kernel: unknown): string | null {
  const { open } = useNotebooks.getState();
  return Object.keys(open).find((path) => open[path]?.kernel.id === kernel) ?? null;
}

function showOutput(path: string, key: string, params: Record<string, unknown>): void {
  const open = current(path);
  if (!open) return;
  if (params['clear'] === true) {
    if (params['wait'] === true) {
      update(path, (state) => ({ clearPending: { ...state.clearPending, [key]: true } }));
    } else {
      changeCell(path, key, (cell) => ({ ...cell, outputs: [] }));
    }
    return;
  }
  const output = readOutput(params['output']);
  if (!output) return;
  const displayId = typeof params['displayId'] === 'string' ? params['displayId'] : null;
  if (displayId && params['update'] === true && output.output_type !== 'stream') {
    if (output.output_type === 'error') return;
    // An update replaces every output showing that display, in any cell.
    changeCells(path, (cells) =>
      cells.map((cell) =>
        cell.outputs.some(
          (shown) =>
            shown.output_type === 'display_data' && shown.transient?.display_id === displayId,
        )
          ? {
              ...cell,
              outputs: cell.outputs.map((shown) =>
                shown.output_type === 'display_data' && shown.transient?.display_id === displayId
                  ? { ...shown, data: output.data, metadata: output.metadata }
                  : shown,
              ),
            }
          : cell,
      ),
    );
    return;
  }
  const shown: Output =
    displayId && output.output_type === 'display_data'
      ? { ...output, transient: { display_id: displayId } }
      : output;
  const clear = Boolean(open.clearPending[key]);
  if (clear) {
    update(path, (state) => {
      const clearPending = { ...state.clearPending };
      delete clearPending[key];
      return { clearPending };
    });
  }
  changeCell(path, key, (cell) => ({
    ...cell,
    outputs: appendOutput(clear ? [] : cell.outputs, shown),
  }));
}

function handleNotification(method: string, params: unknown): void {
  if (!method.startsWith('notebook.') || !params || typeof params !== 'object') return;
  const values = params as Record<string, unknown>;
  const path = pathOfKernel(values['kernel']);
  if (!path) return;
  const key = typeof values['cell'] === 'string' ? values['cell'] : null;
  if (method === 'notebook.output' && key) {
    showOutput(path, key, values);
  } else if (method === 'notebook.input' && key) {
    const prompt = String(values['prompt'] ?? '');
    update(path, () => ({
      question: { cell: key, prompt, password: values['password'] === true },
    }));
  } else if (method === 'notebook.cell' && key) {
    if (values['state'] === 'running') {
      const count = values['executionCount'];
      update(path, (open) => ({ running: { ...open.running, [key]: 'running' } }));
      if (typeof count === 'number') {
        changeCell(path, key, (cell) => ({ ...cell, executionCount: count }));
      }
    } else if (values['state'] === 'done') {
      finish(path, [key]);
    }
  } else if (method === 'notebook.kernel' && values['state'] === 'dead') {
    const kernel = current(path)?.kernel.id ?? null;
    update(path, () => ({
      kernel: { ...NO_KERNEL, error: { message: 'The kernel stopped', missingPackages: [] } },
      ...AT_REST,
    }));
    shutdownKernel(kernel);
  }
}

/** Forgets a notebook and stops its kernel. */
function closeNotebook(path: string): void {
  const open = current(path);
  shutdownKernel(open?.kernel.id ?? null);
  useNotebooks.setState((state) => {
    const { [path]: _closed, ...rest } = state.open;
    const { [path]: _error, ...errors } = state.errors;
    return { open: rest, errors };
  });
}

export function initNotebooks(): void {
  subscribe('engine:notification', ({ method, params }) => handleNotification(method, params));
  subscribe('fs:changed', ({ paths }) => {
    const { open } = useNotebooks.getState();
    for (const path of paths) {
      if (open[path]) void reloadNotebook(path);
    }
  });

  // Kernels run inside the engine and stop with it.
  useEngine.subscribe((engine, previous) => {
    if (engine.state === previous.state || engine.state === 'running') return;
    if (engine.state === 'starting') return;
    useNotebooks.setState((state) => ({
      open: Object.fromEntries(
        Object.entries(state.open).map(([path, open]) => [
          path,
          open.kernel.id ? { ...open, kernel: NO_KERNEL, ...AT_REST } : open,
        ]),
      ),
    }));
  });

  useEditors.subscribe((state, previous) => {
    if (state.tabs === previous.tabs) return;
    const tabs = new Set(
      state.tabs.flatMap((tab) => (tab.input.kind === 'file' ? [tab.input.path] : [])),
    );
    for (const path of Object.keys(useNotebooks.getState().open)) {
      if (!tabs.has(path)) closeNotebook(path);
    }
  });

  useNotebooks.subscribe((state, previous) => {
    for (const [path, open] of Object.entries(state.open)) {
      const before = previous.open[path];
      const dirty = open.version !== open.savedVersion;
      if (!before || dirty !== (before.version !== before.savedVersion)) {
        useEditors.getState().setDirty(editorId({ kind: 'file', path }), dirty);
      }
    }
  });
}
