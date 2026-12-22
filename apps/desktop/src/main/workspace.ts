import {
  lstat,
  mkdir,
  open,
  readdir,
  readFile,
  realpath,
  rename,
  stat,
  writeFile,
} from 'node:fs/promises';
import { basename, dirname, join, resolve } from 'node:path';
import { BrowserWindow, dialog, shell } from 'electron';
import type { DirEntry, FileContent, WorkspaceInfo, WrittenFile } from '@shared/ipc';
import { broadcast } from './broadcast';
import { JsonStore } from './json-store';
import { resolveInside } from './paths';
import { releaseUnsaved } from './unsaved';
import { TreeWatcher } from './watcher';

const MAX_RECENT = 10;
const MAX_TEXT_BYTES = 10 * 1024 * 1024;
const HIDDEN_NAMES = new Set(['.git', '.DS_Store', 'Thumbs.db']);

interface WorkspaceState {
  recent: string[];
  last: string | null;
}

const store = new JsonStore<WorkspaceState>('workspaces', { recent: [], last: null });

let current: WorkspaceInfo | null = null;
let watcher: TreeWatcher | null = null;
const listeners = new Set<(workspace: WorkspaceInfo | null) => void>();

/** Calls `listener` whenever a folder opens or closes in the main process. */
export function onWorkspaceChange(listener: (workspace: WorkspaceInfo | null) => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function changed(workspace: WorkspaceInfo | null): void {
  broadcast('workspace:changed', workspace);
  for (const listener of listeners) listener(workspace);
}

export function currentWorkspace(): WorkspaceInfo | null {
  return current;
}

function requireRoot(): string {
  if (!current) throw new Error('No folder is open');
  return current.root;
}

/** Resolves a path for a file operation, refusing anything outside the open folder. */
export async function workspacePath(path: string): Promise<string> {
  return resolveInside(requireRoot(), path);
}

/**
 * The path of an entry in its folder, for changing the entry itself. `workspacePath`
 * follows a link to what it points to; renaming or deleting a link must act on the link.
 */
async function entryPath(path: string): Promise<string> {
  const absolute = resolve(path);
  return join(await workspacePath(dirname(absolute)), basename(absolute));
}

/**
 * Makes `folder` the open one. Files open from the folder before it close with it, so the
 * user is asked about unsaved ones first; null when they chose to stay.
 */
async function activate(folder: string): Promise<WorkspaceInfo | null> {
  const root = await realpath(folder);
  if (!(await stat(root)).isDirectory()) throw new Error(`Not a folder: ${folder}`);
  if (current && current.root !== root && !(await releaseUnsaved())) return null;

  watcher?.stop();
  current = { root, name: basename(root) || root };
  watcher = new TreeWatcher(root, (paths) => broadcast('fs:changed', { paths }));
  watcher.start();

  await store.update((state) => ({
    recent: [root, ...state.recent.filter((entry) => entry !== root)].slice(0, MAX_RECENT),
    last: root,
  }));
  changed(current);
  return current;
}

export async function openWorkspace(path?: string): Promise<WorkspaceInfo | null> {
  if (path) {
    const { recent } = await store.read();
    if (!recent.includes(path)) throw new Error('Only recent folders can be opened by path');
    return activate(path);
  }
  const window = BrowserWindow.getFocusedWindow();
  const options: Electron.OpenDialogOptions = { properties: ['openDirectory', 'createDirectory'] };
  const result = window
    ? await dialog.showOpenDialog(window, options)
    : await dialog.showOpenDialog(options);
  const [folder] = result.filePaths;
  if (result.canceled || !folder) return null;
  return activate(folder);
}

/** Opens a folder the main process chose, such as a new project. Null when the user stays. */
export function openFolder(folder: string): Promise<WorkspaceInfo | null> {
  return activate(folder);
}

export async function restoreLastWorkspace(): Promise<void> {
  const { last } = await store.read();
  if (!last) return;
  try {
    await activate(last);
  } catch {
    await store.update((state) => ({ ...state, last: null }));
  }
}

export async function closeWorkspace(): Promise<void> {
  if (!(await releaseUnsaved())) return;
  watcher?.stop();
  watcher = null;
  current = null;
  await store.update((state) => ({ ...state, last: null }));
  changed(null);
}

export async function recentWorkspaces(): Promise<string[]> {
  return (await store.read()).recent;
}

/** What a link leads to. One that leads nowhere counts as a file, which says so when opened. */
async function linkKind(path: string): Promise<DirEntry['kind']> {
  try {
    return (await stat(path)).isDirectory() ? 'directory' : 'file';
  } catch {
    return 'file';
  }
}

export async function listDirectory(dir: string): Promise<DirEntry[]> {
  // Entries keep the path they are shown under, so a linked folder's files stay apart from
  // the same files in the folder it leads to.
  const folder = resolve(dir);
  const entries = await readdir(await workspacePath(folder), { withFileTypes: true });
  const listed = await Promise.all(
    entries
      .filter((entry) => !HIDDEN_NAMES.has(entry.name))
      .map(async (entry): Promise<DirEntry> => {
        const path = join(folder, entry.name);
        if (entry.isSymbolicLink()) {
          return { name: entry.name, path, kind: await linkKind(path), link: true };
        }
        return { name: entry.name, path, kind: entry.isDirectory() ? 'directory' : 'file' };
      }),
  );
  return listed.sort((a, b) => {
    if (a.kind !== b.kind) return a.kind === 'directory' ? -1 : 1;
    return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' });
  });
}

async function looksBinary(path: string): Promise<boolean> {
  const handle = await open(path, 'r');
  try {
    const buffer = Buffer.alloc(8192);
    const { bytesRead } = await handle.read(buffer, 0, buffer.length, 0);
    return buffer.subarray(0, bytesRead).includes(0);
  } finally {
    await handle.close();
  }
}

export async function readTextFile(path: string): Promise<FileContent> {
  const resolved = await workspacePath(path);
  const info = await stat(resolved);
  if (info.size > MAX_TEXT_BYTES) {
    throw new Error(`File is larger than ${MAX_TEXT_BYTES / 1024 / 1024} MB`);
  }
  if (await looksBinary(resolved)) throw new Error('File is binary');
  const text = await readFile(resolved, 'utf8');
  return { path: resolved, text, size: info.size, mtimeMs: info.mtimeMs };
}

/** Files up to this size are read whole, for viewers such as the PDF viewer. */
const MAX_BINARY_BYTES = 256 * 1024 * 1024;

export async function readBinaryFile(path: string): Promise<Uint8Array> {
  const resolved = await workspacePath(path);
  const info = await stat(resolved);
  if (!info.isFile()) throw new Error('Not a file');
  if (info.size > MAX_BINARY_BYTES) {
    throw new Error(`File is larger than ${MAX_BINARY_BYTES / 1024 / 1024} MB`);
  }
  return new Uint8Array(await readFile(resolved));
}

export async function writeTextFile(path: string, text: string): Promise<{ mtimeMs: number }> {
  const resolved = await workspacePath(path);
  // A file kept open after its folder was deleted brings the folder back.
  await mkdir(dirname(resolved), { recursive: true });
  await writeFile(resolved, text, 'utf8');
  return { mtimeMs: (await stat(resolved)).mtimeMs };
}

/** Whether anything has this path, a link that leads nowhere included. */
async function exists(path: string): Promise<boolean> {
  try {
    await lstat(path);
    return true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return false;
    throw error;
  }
}

/** Whether each path still has something in the workspace. */
export function filesExist(paths: unknown): Promise<boolean[]> {
  if (!Array.isArray(paths)) throw new Error('Expected a list of paths');
  return Promise.all(paths.map((path) => workspacePath(String(path)).then(exists, () => false)));
}

/** Writes new files inside the workspace, refusing to replace any that exist. */
export async function writeFiles(files: WrittenFile[]): Promise<void> {
  if (!Array.isArray(files) || files.length > 64) throw new Error('Expected a list of files');
  for (const file of files) {
    const valid =
      typeof file?.path === 'string' &&
      (file.bytes === undefined || file.bytes instanceof Uint8Array) &&
      (file.text === undefined || typeof file.text === 'string');
    if (!valid) throw new Error('Each file needs a path and text or bytes');
  }
  const resolved = await Promise.all(files.map((file) => workspacePath(file.path)));
  for (const path of resolved) {
    if (await exists(path)) throw new Error(`${basename(path)} already exists`);
  }
  for (const [index, file] of files.entries()) {
    const path = resolved[index]!;
    await mkdir(dirname(path), { recursive: true });
    if (file.bytes) await writeFile(path, file.bytes, { flag: 'wx' });
    else await writeFile(path, file.text ?? '', { encoding: 'utf8', flag: 'wx' });
  }
}

/** Creates an empty file or a folder, along with the folders above it that are missing. */
export async function createEntry(path: string, kind: 'file' | 'directory'): Promise<void> {
  const resolved = await workspacePath(path);
  await mkdir(dirname(resolved), { recursive: true });
  if (kind === 'directory') {
    await mkdir(resolved);
  } else {
    await writeFile(resolved, '', { flag: 'wx' });
  }
}

/** Whether two paths that differ only in capitals are one entry, on a disk that ignores case. */
async function sameEntry(a: string, b: string): Promise<boolean> {
  if (a.toLowerCase() !== b.toLowerCase()) return false;
  const [first, second] = await Promise.all([
    lstat(a, { bigint: true }),
    lstat(b, { bigint: true }),
  ]);
  return first.ino === second.ino && first.dev === second.dev;
}

export async function renameEntry(from: string, to: string): Promise<void> {
  const source = await entryPath(from);
  const target = await entryPath(to);
  if ((await exists(target)) && !(await sameEntry(source, target))) {
    throw new Error(`${basename(target)} already exists`);
  }
  await rename(source, target);
}

export async function trashEntry(path: string): Promise<void> {
  await shell.trashItem(await entryPath(path));
}

export async function revealEntry(path: string): Promise<void> {
  shell.showItemInFolder(await entryPath(path));
}
