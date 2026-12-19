import { mkdir, readdir, realpath, stat, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, join } from 'node:path';
import { BrowserWindow, dialog } from 'electron';
import type { ProjectCreated, WrittenFile } from '@shared/ipc';
import { resolveInside } from './paths';
import { openFolder } from './workspace';

/** More than any generated project holds; a guard against a runaway request. */
const MAX_FILES = 256;
const WINDOWS_RESERVED = /^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$/i;

/** A folder name that is one plain name: no separators, nothing Windows refuses. */
function checkFolderName(name: unknown): string {
  const valid =
    typeof name === 'string' &&
    name.trim() === name &&
    name.length > 0 &&
    name.length <= 100 &&
    name !== '.' &&
    name !== '..' &&
    !name.endsWith('.') &&
    // eslint-disable-next-line no-control-regex
    !/[<>:"/\\|?*\u0000-\u001f]/.test(name) &&
    !WINDOWS_RESERVED.test(name);
  if (!valid) throw new Error('The project folder needs a plain name');
  return name;
}

/** Files with relative paths that stay inside the project, and text or bytes each. */
function checkFiles(files: unknown): WrittenFile[] {
  if (!Array.isArray(files) || files.length === 0 || files.length > MAX_FILES)
    throw new Error('Expected a list of files');
  for (const file of files as WrittenFile[]) {
    const parts = typeof file?.path === 'string' ? file.path.split(/[\\/]/) : [];
    const valid =
      parts.length > 0 &&
      !isAbsolute(file.path) &&
      !/^[a-z]:/i.test(file.path) &&
      parts.every((part) => part && part !== '.' && part !== '..') &&
      (file.bytes === undefined || file.bytes instanceof Uint8Array) &&
      (file.text === undefined || typeof file.text === 'string');
    if (!valid) throw new Error(`Not a path inside the project: ${String(file?.path)}`);
  }
  return files as WrittenFile[];
}

async function exists(path: string): Promise<boolean> {
  try {
    await stat(path);
    return true;
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return false;
    throw error;
  }
}

/** `name` inside `parent`, or name-2, name-3 and so on when it is taken. */
async function freeFolder(parent: string, name: string): Promise<string> {
  let candidate = join(parent, name);
  for (let n = 2; await exists(candidate); n += 1) candidate = join(parent, `${name}-${n}`);
  return candidate;
}

/**
 * Writes a generated project where the user chooses. An empty folder holds the project
 * itself; any other folder gets a new folder for it, named `name` or the first free
 * name after it. Opens the project as the workspace when `open` is set. Returns null
 * when the user cancels.
 */
export async function createProject(
  name: unknown,
  files: unknown,
  open: unknown,
): Promise<ProjectCreated | null> {
  const folderName = checkFolderName(name);
  const checked = checkFiles(files);
  const window = BrowserWindow.getFocusedWindow();
  const options: Electron.OpenDialogOptions = {
    title: 'Choose where to make the project',
    buttonLabel: 'Make the project here',
    properties: ['openDirectory', 'createDirectory', 'promptToCreate'],
  };
  const result = window
    ? await dialog.showOpenDialog(window, options)
    : await dialog.showOpenDialog(options);
  const [chosen] = result.filePaths;
  if (result.canceled || !chosen) return null;
  await mkdir(chosen, { recursive: true });
  const empty = (await readdir(chosen)).length === 0;
  const folder = empty ? chosen : await freeFolder(chosen, folderName);
  // Without `recursive`, a folder made in the meantime is reported rather than reused.
  if (!empty) await mkdir(folder);
  const root = await realpath(folder);
  for (const file of checked) {
    const path = await resolveInside(root, join(root, file.path));
    await mkdir(dirname(path), { recursive: true });
    if (file.bytes) await writeFile(path, file.bytes, { flag: 'wx' });
    else await writeFile(path, file.text ?? '', { encoding: 'utf8', flag: 'wx' });
  }
  const opened = open === true;
  if (opened) await openFolder(root);
  return { root, opened };
}
