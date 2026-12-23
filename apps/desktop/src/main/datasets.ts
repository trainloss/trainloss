import { readdir, realpath, stat } from 'node:fs/promises';
import { basename, dirname, join, relative } from 'node:path';
import { BrowserWindow, dialog } from 'electron';
import { isDataFile, isScannedDataFile } from '@shared/datasets';
import type { DownloadedDataset, DownloadedSplit, LocalDataset } from '@shared/hub';
import { JsonStore } from './json-store';
import { SKIP_DIRS } from './models/local';
import { isInside } from './paths';
import { currentWorkspace } from './workspace';

const MAX_RECENT = 20;
/** Files counted in one dataset, the most the engine reads. */
const MAX_FILES = 2000;
const store = new JsonStore<{ recent: string[]; downloaded: DownloadedDataset[] }>('datasets', {
  recent: [],
  downloaded: [],
});

/**
 * The engine may read datasets inside the open folder, ones picked in a dialog, and ones
 * TrainLoss downloaded.
 */
export async function assertDatasetPath(path: string): Promise<string> {
  const real = await realpath(path);
  const workspace = currentWorkspace();
  if (workspace && isInside(workspace.root, real)) return real;
  const { recent, downloaded } = await store.read();
  const allowed = [...recent, ...downloaded.map((dataset) => dataset.path)];
  if (allowed.includes(path) || allowed.includes(real)) return real;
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
  await store.update((state) => ({
    ...state,
    recent: [path, ...state.recent.filter((entry) => entry !== path)].slice(0, MAX_RECENT),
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

/** How many data files a dataset has and their size, or null when it has none any more. */
async function measure(path: string): Promise<{ files: number; bytes: number } | null> {
  let files = 0;
  let bytes = 0;
  let visited = 0;
  const walk = async (folder: string): Promise<void> => {
    visited += 1;
    for (const entry of await readdir(folder, { withFileTypes: true })) {
      if (files >= MAX_FILES || visited > MAX_FILES) return;
      const inside = join(folder, entry.name);
      if (entry.isDirectory()) {
        if (!SKIP_DIRS.has(entry.name) && !entry.name.startsWith('.')) await walk(inside);
      } else if (isDataFile(entry.name)) {
        files += 1;
        bytes += (await stat(inside)).size;
      }
    }
  };
  try {
    const info = await stat(path);
    if (info.isFile()) return { files: 1, bytes: info.size };
    await walk(path);
  } catch {
    return null;
  }
  return files ? { files, bytes } : null;
}

/** The datasets TrainLoss downloaded that are still where it put them. */
export async function downloadedDatasets(): Promise<DownloadedDataset[]> {
  const { downloaded } = await store.read();
  const there = await Promise.all(downloaded.map(({ path }) => measure(path)));
  return downloaded.filter((_dataset, index) => there[index]);
}

/** Remembers a finished download. Gives every split the folder holds now. */
export async function recordDownload(
  dataset: Omit<DownloadedDataset, 'splits'>,
  splits: readonly DownloadedSplit[],
): Promise<DownloadedSplit[]> {
  const { downloaded } = await store.read();
  const before = downloaded.find(({ path }) => path === dataset.path);
  const kept = (before?.splits ?? []).filter(
    ({ name, files }) => !splits.some((split) => split.name === name && split.files >= files),
  );
  const all = [...splits.filter((split) => !kept.some(({ name }) => name === split.name)), ...kept];
  await store.update((state) => ({
    ...state,
    downloaded: [
      { ...dataset, splits: all },
      ...state.downloaded.filter(({ path }) => path !== dataset.path),
    ],
  }));
  return all;
}

/** Forgets a downloaded dataset that was removed. */
export async function forgetDownload(path: string): Promise<void> {
  await store.update((state) => ({
    ...state,
    downloaded: state.downloaded.filter((dataset) => dataset.path !== path),
  }));
}

/** Every dataset on this computer that TrainLoss knows of, each once. */
export async function datasetLibrary(): Promise<LocalDataset[]> {
  const root = currentWorkspace()?.root;
  const [scanned, recent, { downloaded }] = await Promise.all([
    scanDatasets(),
    recentDatasets(),
    store.read(),
  ]);
  const repositories = new Map(downloaded.map(({ path, repository }) => [path, repository]));
  const places: Pick<LocalDataset, 'path' | 'name' | 'place'>[] = [
    ...scanned.map((path) => ({
      path,
      name: (root && relative(root, path).replaceAll('\\', '/')) || basename(path),
      place: 'project' as const,
    })),
    ...downloaded.map(({ path }) => ({ path, name: basename(path), place: 'downloaded' as const })),
    ...recent.map((path) => ({ path, name: basename(path), place: 'recent' as const })),
  ];
  const seen = new Set<string>();
  const once = places.filter(({ path }) => !seen.has(path) && seen.add(path));
  const sizes = await Promise.all(once.map(({ path }) => measure(path)));
  return once.flatMap((dataset, index) => {
    const size = sizes[index];
    if (!size) return [];
    // A file's dataset is known by the folder it was downloaded to.
    const repository = repositories.get(dataset.path) ?? repositories.get(dirname(dataset.path));
    return [{ ...dataset, ...size, repository: repository ?? null }];
  });
}
