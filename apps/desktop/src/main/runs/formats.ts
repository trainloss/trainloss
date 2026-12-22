import { CHECKPOINT_FOLDER, type RunRow } from '@shared/runs';

/**
 * Parsers for training logs. Each returns rows of the numeric fields in a record; other
 * fields are dropped. Nested objects are flattened with `/`, as in `train/loss`. NaN and
 * infinity are values like any other: they are what shows that a run diverged.
 */

const MAX_DEPTH = 3;

/** Stands for NaN while a text is parsed. */
const NAN = '\u0000NaN';
/** The numbers Python writes that JSON has no way to write, and strings, to leave them alone. */
const PYTHON_NUMBER = /"(?:[^"\\]|\\.)*"|-?\bInfinity\b|\bNaN\b/g;

/** Parses JSON as Python's json module writes it, with NaN, Infinity and -Infinity. */
export function parsePythonJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch (error) {
    if (!/NaN|Infinity/.test(text)) throw error;
  }
  const standard = text.replace(PYTHON_NUMBER, (token) => {
    if (token.startsWith('"')) return token;
    return token === 'NaN' ? JSON.stringify(NAN) : token.replace('Infinity', '1e999');
  });
  return JSON.parse(standard, (_key, value: unknown) => (value === NAN ? Number.NaN : value));
}

function flatten(value: unknown, prefix: string, row: RunRow, depth: number): void {
  if (typeof value === 'number') {
    if (prefix) row[prefix] = value;
    return;
  }
  if (!value || typeof value !== 'object' || Array.isArray(value) || depth >= MAX_DEPTH) return;
  for (const [key, inner] of Object.entries(value)) {
    flatten(inner, prefix ? `${prefix}/${key}` : key, row, depth + 1);
  }
}

export function numericFields(record: unknown): RunRow {
  const row: RunRow = {};
  flatten(record, '', row, 0);
  return row;
}

/**
 * Parses the complete lines of a JSON Lines chunk. `consumed` is the byte length of those
 * lines; a final line without a newline is left for the next read, since a training
 * script may still be writing it.
 */
export function parseJsonLines(chunk: Buffer): { rows: RunRow[]; consumed: number } {
  const end = chunk.lastIndexOf(0x0a);
  if (end === -1) return { rows: [], consumed: 0 };
  const rows: RunRow[] = [];
  for (const line of chunk.subarray(0, end).toString('utf8').split('\n')) {
    const text = line.trim();
    if (!text) continue;
    try {
      const row = numericFields(parsePythonJson(text));
      if (Object.keys(row).length) rows.push(row);
    } catch {
      // A line that is not JSON, such as a stray print, is skipped.
    }
  }
  return { rows, consumed: end + 1 };
}

function csvCells(line: string): string[] {
  return line.split(',').map((cell) => cell.trim().replace(/^"(.*)"$/, '$1'));
}

/** The number in a cell, or null. Python writes `nan`, `inf` and `-inf`. */
function cellNumber(cell: string): number | null {
  const special = /^([+-]?)(?:(nan)|inf(?:inity)?)$/i.exec(cell);
  if (special) return special[2] ? Number.NaN : special[1] === '-' ? -Infinity : Infinity;
  const value = cell === '' ? Number.NaN : Number(cell);
  return Number.isFinite(value) ? value : null;
}

/** Parses complete CSV lines after the header, as Lightning's CSVLogger writes them. */
export function parseCsv(header: string, chunk: Buffer): { rows: RunRow[]; consumed: number } {
  const end = chunk.lastIndexOf(0x0a);
  if (end === -1) return { rows: [], consumed: 0 };
  const names = csvCells(header);
  const rows: RunRow[] = [];
  for (const line of chunk.subarray(0, end).toString('utf8').split('\n')) {
    if (!line.trim()) continue;
    const row: RunRow = {};
    csvCells(line).forEach((cell, index) => {
      const name = names[index];
      const value = cellNumber(cell);
      if (name && value !== null) row[name] = value;
    });
    if (Object.keys(row).length) rows.push(row);
  }
  return { rows, consumed: end + 1 };
}

/** Rows of a Hugging Face Trainer state: its `log_history`. */
export function parseTrainerState(text: string): RunRow[] {
  const state = parsePythonJson(text) as { log_history?: unknown };
  if (!Array.isArray(state.log_history)) return [];
  return state.log_history.map(numericFields).filter((row) => Object.keys(row).length > 0);
}

/** The checkpoint folder with the highest step, from names like `checkpoint-1500`. */
export function latestCheckpoint(names: string[]): string | null {
  let best: { name: string; step: number } | null = null;
  for (const name of names) {
    const match = CHECKPOINT_FOLDER.exec(name);
    if (!match) continue;
    const step = Number(match[1]);
    if (!best || step > best.step) best = { name, step };
  }
  return best?.name ?? null;
}
