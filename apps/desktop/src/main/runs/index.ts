import { open, readdir, readFile, stat } from 'node:fs/promises';
import { basename, join } from 'node:path';
import {
  CHECKPOINT_FOLDER,
  runFileFormat,
  TRAINER_STATE,
  type RunChunk,
  type RunEntry,
} from '@shared/runs';
import { SKIP_DIRS } from '../models/local';
import { currentWorkspace, workspacePath } from '../workspace';
import { latestCheckpoint, parseCsv, parseJsonLines, parseTrainerState } from './formats';

/** A read returns at most this much; the renderer reads again while `more` is true. */
const MAX_CHUNK = 16 * 1024 * 1024;
const MAX_HEADER = 64 * 1024;

/** Finds training logs in the open folder. */
export async function scanRuns(maxDepth = 6, limit = 500): Promise<RunEntry[]> {
  const workspace = currentWorkspace();
  if (!workspace) return [];
  const found: RunEntry[] = [];
  let visited = 0;
  const walk = async (folder: string, depth: number): Promise<void> => {
    if (found.length >= limit || visited > 20_000) return;
    visited += 1;
    let entries;
    try {
      entries = await readdir(folder, { withFileTypes: true });
    } catch {
      return;
    }
    const names = entries.map((entry) => entry.name);
    const checkpoint = latestCheckpoint(
      entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name),
    );
    if (names.includes(TRAINER_STATE) || checkpoint) {
      found.push({ path: folder, format: 'trainer' });
    }
    for (const entry of entries) {
      const format = entry.isFile() ? runFileFormat(entry.name) : null;
      if (format) found.push({ path: join(folder, entry.name), format });
    }
    if (depth >= maxDepth) return;
    for (const entry of entries) {
      const skip =
        !entry.isDirectory() ||
        SKIP_DIRS.has(entry.name) ||
        entry.name.startsWith('.') ||
        // A Trainer folder's checkpoints belong to it.
        CHECKPOINT_FOLDER.test(entry.name);
      if (!skip) await walk(join(folder, entry.name), depth + 1);
    }
  };
  await walk(workspace.root, 0);
  return found;
}

/** The newer of an output folder's own state and its latest checkpoint's. */
async function trainerStateFile(folder: string): Promise<string> {
  const names = await readdir(folder);
  const checkpoint = latestCheckpoint(names);
  const candidates = [
    join(folder, TRAINER_STATE),
    ...(checkpoint ? [join(folder, checkpoint, TRAINER_STATE)] : []),
  ];
  let newest: { path: string; time: number } | null = null;
  for (const path of candidates) {
    try {
      const { mtimeMs } = await stat(path);
      if (!newest || mtimeMs > newest.time) newest = { path, time: mtimeMs };
    } catch {
      // Not written yet.
    }
  }
  if (!newest) throw new Error('No trainer_state.json found');
  return newest.path;
}

async function readRange(path: string, start: number, length: number): Promise<Buffer> {
  const handle = await open(path, 'r');
  try {
    const buffer = Buffer.alloc(length);
    const { bytesRead } = await handle.read(buffer, 0, length, start);
    return buffer.subarray(0, bytesRead);
  } finally {
    await handle.close();
  }
}

/**
 * Reads a run's records from `offset` on. A file that shrank was rewritten, so it is read
 * again from the start. A Trainer state is always read whole.
 */
export async function readRun(path: string, offset: number): Promise<RunChunk> {
  const resolved = await workspacePath(path);
  const info = await stat(resolved);
  if (info.isDirectory()) {
    const rows = parseTrainerState(await readFile(await trainerStateFile(resolved), 'utf8'));
    return { rows, offset: 0, reset: true, more: false };
  }
  const format = runFileFormat(basename(resolved)) ?? 'jsonl';
  const reset = !Number.isInteger(offset) || offset <= 0 || offset > info.size;
  let start = reset ? 0 : offset;

  let header = '';
  if (format === 'csv') {
    const head = await readRange(resolved, 0, Math.min(info.size, MAX_HEADER));
    const end = head.indexOf(0x0a);
    if (end === -1) return { rows: [], offset: 0, reset, more: false };
    header = head.subarray(0, end).toString('utf8').replace(/\r$/, '');
    start = Math.max(start, end + 1);
  }

  const chunk = await readRange(resolved, start, Math.min(info.size - start, MAX_CHUNK));
  const { rows, consumed } = format === 'csv' ? parseCsv(header, chunk) : parseJsonLines(chunk);
  const next = start + consumed;
  return { rows, offset: next, reset, more: consumed > 0 && next < info.size };
}
