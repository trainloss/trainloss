/**
 * Reads and writes Jupyter notebooks (nbformat 4). Multiline strings are joined while a
 * notebook is open and split into lines again on save, and keys are written sorted with
 * one-space indents, as Jupyter writes them, so saving an unchanged notebook keeps its
 * bytes. Fields this app does not use are kept as they were.
 */

export type JsonObject = Record<string, unknown>;

export interface StreamOutput {
  output_type: 'stream';
  name: string;
  text: string;
}

export interface DataOutput {
  output_type: 'display_data' | 'execute_result';
  data: JsonObject;
  metadata: JsonObject;
  execution_count?: number | null;
  /** Kernel data that is not saved, such as the id that later updates replace. */
  transient?: { display_id?: string };
}

export interface ErrorOutput {
  output_type: 'error';
  ename: string;
  evalue: string;
  traceback: string[];
}

export type Output = StreamOutput | DataOutput | ErrorOutput;

export type CellType = 'code' | 'markdown' | 'raw';

export interface Cell {
  /** Identity while the notebook is open; not saved. */
  key: string;
  type: CellType;
  source: string;
  /** The saved cell id, required from nbformat 4.5. */
  id?: string;
  metadata: JsonObject;
  outputs: Output[];
  executionCount: number | null;
  /** Fields of the saved cell this app does not edit, such as attachments. */
  extra: JsonObject;
}

export interface Notebook {
  cells: Cell[];
  metadata: JsonObject;
  nbformat: number;
  nbformatMinor: number;
  extra: JsonObject;
}

const SPLIT_MIME_TYPES = new Set(['application/javascript', 'image/svg+xml']);

let keys = 0;
export function cellKey(): string {
  keys += 1;
  return `cell-${keys}`;
}

/** A random cell id in the form nbformat generates: 8 hex digits. */
export function randomCellId(): string {
  return crypto.randomUUID().replace(/-/g, '').slice(0, 8);
}

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function joinLines(value: unknown): string {
  if (Array.isArray(value)) return value.map((part) => String(part)).join('');
  return typeof value === 'string' ? value : '';
}

/** Splits text into lines that keep their line endings, as Python's splitlines(True). */
export function splitLines(text: string): string[] {
  return text.match(/[^\n]*\n|[^\n]+/g) ?? [];
}

function isTextMime(mime: string): boolean {
  return mime.startsWith('text/') || SPLIT_MIME_TYPES.has(mime);
}

function readBundle(data: unknown): JsonObject {
  if (!isObject(data)) return {};
  const bundle: JsonObject = {};
  for (const [mime, value] of Object.entries(data)) {
    bundle[mime] = Array.isArray(value) && isTextMime(mime) ? joinLines(value) : value;
  }
  return bundle;
}

export function readOutput(raw: unknown): Output | null {
  if (!isObject(raw)) return null;
  const type = raw['output_type'];
  if (type === 'stream') {
    return {
      ...raw,
      output_type: 'stream',
      name: String(raw['name'] ?? 'stdout'),
      text: joinLines(raw['text']),
    };
  }
  if (type === 'error') {
    return {
      ...raw,
      output_type: 'error',
      ename: String(raw['ename'] ?? ''),
      evalue: String(raw['evalue'] ?? ''),
      traceback: Array.isArray(raw['traceback']) ? raw['traceback'].map(String) : [],
    };
  }
  if (type === 'display_data' || type === 'execute_result') {
    return {
      ...raw,
      output_type: type,
      data: readBundle(raw['data']),
      metadata: isObject(raw['metadata']) ? raw['metadata'] : {},
    } as DataOutput;
  }
  return null;
}

function readCell(raw: unknown): Cell | null {
  if (!isObject(raw)) return null;
  const {
    cell_type: type,
    source,
    id,
    metadata,
    outputs,
    execution_count: executionCount,
    ...extra
  } = raw;
  if (type !== 'code' && type !== 'markdown' && type !== 'raw') return null;
  return {
    key: cellKey(),
    type,
    source: joinLines(source),
    ...(typeof id === 'string' ? { id } : {}),
    metadata: isObject(metadata) ? metadata : {},
    outputs:
      type === 'code' && Array.isArray(outputs)
        ? outputs.map(readOutput).filter((output): output is Output => output !== null)
        : [],
    executionCount: typeof executionCount === 'number' ? executionCount : null,
    extra,
  };
}

/** A notebook with one empty code cell, as Jupyter creates for Python. */
export function emptyNotebook(): Notebook {
  return {
    cells: [newCell('code', 5)],
    metadata: {
      kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' },
      language_info: { name: 'python' },
    },
    nbformat: 4,
    nbformatMinor: 5,
    extra: {},
  };
}

export function newCell(type: CellType, nbformatMinor: number): Cell {
  return {
    key: cellKey(),
    type,
    source: '',
    ...(nbformatMinor >= 5 ? { id: randomCellId() } : {}),
    metadata: {},
    outputs: [],
    executionCount: null,
    extra: {},
  };
}

/** Parses a notebook file. An empty file is a new notebook. */
export function parseNotebook(text: string): Notebook {
  if (!text.trim()) return emptyNotebook();
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new Error('The notebook is not valid JSON');
  }
  if (!isObject(raw)) throw new Error('The notebook is not valid JSON');
  const { cells, metadata, nbformat, nbformat_minor: minor, ...extra } = raw;
  if (nbformat !== 4) {
    throw new Error(`Notebook format ${String(nbformat)} is not supported. Use format 4.`);
  }
  return {
    cells: Array.isArray(cells)
      ? cells.map(readCell).filter((cell): cell is Cell => cell !== null)
      : [],
    metadata: isObject(metadata) ? metadata : {},
    nbformat: 4,
    nbformatMinor: typeof minor === 'number' ? minor : 0,
    extra,
  };
}

function writeBundle(data: JsonObject): JsonObject {
  const bundle: JsonObject = {};
  for (const [mime, value] of Object.entries(data)) {
    bundle[mime] = typeof value === 'string' && isTextMime(mime) ? splitLines(value) : value;
  }
  return bundle;
}

export function writeOutput(output: Output): JsonObject {
  if (output.output_type === 'stream') return { ...output, text: splitLines(output.text) };
  if (output.output_type === 'error') return { ...output };
  const { transient: _transient, ...saved } = output;
  return { ...saved, data: writeBundle(output.data) };
}

function writeCell(cell: Cell, nbformatMinor: number): JsonObject {
  const saved: JsonObject = {
    ...cell.extra,
    cell_type: cell.type,
    metadata: cell.metadata,
    source: splitLines(cell.source),
  };
  const id = cell.id ?? (nbformatMinor >= 5 ? randomCellId() : undefined);
  if (id !== undefined) saved['id'] = id;
  if (cell.type === 'code') {
    saved['execution_count'] = cell.executionCount;
    saved['outputs'] = cell.outputs.map(writeOutput);
  }
  return saved;
}

function sortKeys(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortKeys);
  if (!isObject(value)) return value;
  const sorted: JsonObject = {};
  for (const key of Object.keys(value).sort()) sorted[key] = sortKeys(value[key]);
  return sorted;
}

/** Writes a notebook the way Jupyter does: sorted keys, one-space indent, final newline. */
export function serializeNotebook(notebook: Notebook): string {
  const raw = {
    ...notebook.extra,
    cells: notebook.cells.map((cell) => writeCell(cell, notebook.nbformatMinor)),
    metadata: notebook.metadata,
    nbformat: notebook.nbformat,
    nbformat_minor: notebook.nbformatMinor,
  };
  return `${JSON.stringify(sortKeys(raw), null, 1)}\n`;
}

/**
 * Applies carriage returns the way a terminal shows them: text after a `\r` replaces the
 * line so far. A trailing `\r` is kept so the next chunk replaces the line.
 */
export function applyCarriageReturns(text: string): string {
  if (!text.includes('\r')) return text;
  return text
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map((line) => line.replace(/^[^\n]*\r(?=[^\r])/, ''))
    .join('\n');
}

/** Adds an output to a cell's outputs, joining consecutive text on the same stream. */
export function appendOutput(outputs: Output[], output: Output): Output[] {
  const last = outputs[outputs.length - 1];
  if (output.output_type === 'stream') {
    if (last?.output_type === 'stream' && last.name === output.name) {
      return [
        ...outputs.slice(0, -1),
        { ...last, text: applyCarriageReturns(last.text + output.text) },
      ];
    }
    return [...outputs, { ...output, text: applyCarriageReturns(output.text) }];
  }
  return [...outputs, output];
}
