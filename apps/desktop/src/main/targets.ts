import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { parseTargets, TARGETS_FILE, TARGETS_STARTER, type TargetsResult } from '@shared/targets';
import { currentWorkspace } from './workspace';

function targetsPath(): string | null {
  const workspace = currentWorkspace();
  return workspace ? join(workspace.root, ...TARGETS_FILE.split('/')) : null;
}

/** The open project's run targets. A project without the file has none. */
export async function readTargets(): Promise<TargetsResult> {
  const path = targetsPath();
  if (!path) return { targets: [], error: null };
  try {
    return parseTargets(await readFile(path, 'utf8'));
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return { targets: [], error: null };
    throw error;
  }
}

/** Returns the targets file, writing a starter target first if the project has none. */
export async function createTargets(): Promise<string> {
  const path = targetsPath();
  if (!path) throw new Error('No folder is open');
  await mkdir(dirname(path), { recursive: true });
  try {
    await writeFile(path, TARGETS_STARTER, { encoding: 'utf8', flag: 'wx' });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
  }
  return path;
}
