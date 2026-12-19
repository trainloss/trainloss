import type { ProjectFile } from '@trainloss/models';
import { invoke } from '../../../lib/bridge';

/** Files that mark a folder as a Python project. */
const PYTHON_MARKERS = ['pyproject.toml', 'setup.py', 'setup.cfg', 'requirements.txt', 'Pipfile'];

/** Folders a package added to a project shares with what is already there. */
const SHARED_FOLDERS = new Set(['src', 'tests', 'weights', 'samples']);

/** What the open folder holds, as far as placing a project in it goes. */
export interface WorkspaceScan {
  /** Names at the top of the folder. */
  names: Set<string>;
  /** Paths, relative and with forward slashes, of the top entries and those one level into the shared folders. */
  existing: Set<string>;
  python: boolean;
  /** The folder has src/, where an added package goes by default. */
  src: boolean;
  empty: boolean;
}

export function separatorOf(root: string): string {
  return root.includes('\\') ? '\\' : '/';
}

/** A path inside `root`, from a relative path with forward slashes. */
export function joinPath(root: string, relative: string): string {
  const separator = separatorOf(root);
  return [root.replace(/[\\/]+$/, ''), ...relative.split('/').filter(Boolean)].join(separator);
}

export async function scanWorkspace(root: string): Promise<WorkspaceScan> {
  const list = async (relative: string) => {
    try {
      return await invoke('fs:list', relative ? joinPath(root, relative) : root);
    } catch {
      return [];
    }
  };
  const top = await list('');
  const names = new Set(top.map((entry) => entry.name));
  const existing = new Set(names);
  for (const folder of SHARED_FOLDERS) {
    if (!top.some((entry) => entry.name === folder && entry.kind === 'directory')) continue;
    for (const entry of await list(folder)) existing.add(`${folder}/${entry.name}`);
  }
  return {
    names,
    existing,
    python: PYTHON_MARKERS.some((marker) => names.has(marker)),
    src: top.some((entry) => entry.name === 'src' && entry.kind === 'directory'),
    empty: top.length === 0,
  };
}

/** The first of name, name-2, name-3 … that the folder does not hold. */
export function freeName(name: string, taken: Set<string>): string {
  let candidate = name;
  for (let n = 2; taken.has(candidate); n += 1) candidate = `${name}-${n}`;
  return candidate;
}

/**
 * The files or folders of a project that would land on something already in the open
 * folder: the package's folder, or a test, weights or sample file of the same name.
 */
export function clashes(files: readonly ProjectFile[], scan: WorkspaceScan): string[] {
  const found = new Set<string>();
  for (const file of files) {
    const parts = file.path.split('/');
    const first = parts[0]!;
    const second = parts.slice(0, 2).join('/');
    if (scan.existing.has(second) && parts.length >= 2) found.add(second);
    else if (scan.existing.has(first) && !SHARED_FOLDERS.has(first)) found.add(first);
  }
  return [...found].sort();
}
