import { readdir, realpath } from 'node:fs/promises';
import { join } from 'node:path';
import { BrowserWindow, dialog } from 'electron';
import { isScannedDataFile } from '@shared/datasets';
import { JsonStore } from './json-store';
import { SKIP_DIRS } from './models/local';
import { isInside } from './paths';
import { currentWorkspace } from './workspace';

const MAX_RECENT = 20;
const store = new JsonStore<{ recent: string[] }>('datasets', { recent: [] });

/** The engine may read datasets inside the open folder, or ones picked in a dialog. */
export async function assertDatasetPath(path: string): Promise<string> {
  const real = await realpath(path);
  const workspace = currentWorkspace();
  if (workspace && isInside(workspace.root, real)) return real;
  const { recent } = await store.read();
  if (recent.includes(path) || recent.includes(real)) return real;
  throw new Error('Open the dataset from the Datasets view first');
}

export async function chooseDataset(kind: 'file' | 'folder'): Promise<string | null> {
  const window = BrowserWindow.getFocusedWindow();
  const options: Electron.OpenDialogOptions =
    kind === 'folder'
      ? { title: 'Open dataset folder', properties: ['openDirectory'] }
      : {
          title: 'Open dataset file',
          properties: ['openFile'],
          filters: [{ name: 'Datasets', extensions: ['jsonl', 'json', 'gz', 'parquet', 'txt'] }],
        };
  const result = window
    ? await dialog.showOpenDialog(window, options)
    : await dialog.showOpenDialog(options);
  const [path] = result.filePaths;
  if (result.canceled || !path) return null;
  await store.update(({ recent }) => ({
    recent: [path, ...recent.filter((entry) => entry !== path)].slice(0, MAX_RECENT),
  }));
  return path;
}

export async function recentDatasets(): Promise<string[]> {
  return (await store.read()).recent;
}

/** Folders in the open folder that hold JSON Lines or Parquet files. */
export async function scanDatasets(maxDepth = 5, limit = 200): Promise<string[]> {
  const workspace = currentWorkspace();
  if (!workspace) return [];
  const found: string[] = [];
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
    if (entries.some((entry) => entry.isFile() && isScannedDataFile(entry.name)))
      found.push(folder);
    if (depth >= maxDepth) return;
    for (const entry of entries) {
      if (entry.isDirectory() && !SKIP_DIRS.has(entry.name) && !entry.name.startsWith('.')) {
        await walk(join(folder, entry.name), depth + 1);
      }
    }
  };
  await walk(workspace.root, 0);
  return found;
}
