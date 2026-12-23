import { realpath } from 'node:fs/promises';
import { basename } from 'node:path';
import { BrowserWindow, dialog } from 'electron';
import { weightFiles } from '@shared/model-files';
import { parseModelSource, type ModelInfo } from '@shared/models';
import { HubError } from '../hub/client';
import { JsonStore } from '../json-store';
import { isInside } from '../paths';
import { currentWorkspace } from '../workspace';
import { inspectHub } from './hub';
import {
  cacheFolder,
  findModelFolders,
  huggingFaceCache,
  inspectLocal,
  listCachedModels,
  resolveCacheSnapshot,
} from './local';

const MAX_RECENT = 20;
const store = new JsonStore<{ recent: string[] }>('models', { recent: [] });

/**
 * The renderer may inspect models inside the open folder, in the Hugging Face cache, or
 * ones the user picked in a dialog.
 */
export async function assertModelPath(path: string): Promise<string> {
  const real = await realpath(path);
  const workspace = currentWorkspace();
  if (workspace && isInside(workspace.root, real)) return real;
  try {
    if (isInside(await realpath(huggingFaceCache()), real)) return real;
  } catch {
    // No cache folder.
  }
  const { recent } = await store.read();
  if (recent.includes(path) || recent.includes(real)) return real;
  throw new Error('Open the model from the Models view first');
}

async function remember(path: string): Promise<void> {
  await store.update(({ recent }) => ({
    recent: [path, ...recent.filter((entry) => entry !== path)].slice(0, MAX_RECENT),
  }));
}

/**
 * A Hub model read from its downloaded copy, or null when its weights are not here. It
 * keeps its name on the Hub, so it stays the same model in the same tab once downloaded.
 */
async function inspectDownloaded(source: string, repo: string): Promise<ModelInfo | null> {
  try {
    const folder = await resolveCacheSnapshot(cacheFolder(repo));
    const info = await inspectLocal(folder);
    if (!weightFiles(info.files)) return null;
    return { ...info, source, name: repo, path: null, cached: folder, revision: basename(folder) };
  } catch {
    return null;
  }
}

export async function inspectModel(source: string): Promise<ModelInfo> {
  const parsed = parseModelSource(source);
  if (parsed.kind === 'hub') {
    const downloaded =
      parsed.revision === 'main' ? await inspectDownloaded(source, parsed.repo) : null;
    // The Hub is asked when something is missing here, such as a tokenizer.
    if (downloaded?.config && downloaded.hasTokenizer) return downloaded;
    try {
      return await inspectHub(parsed.repo, parsed.revision);
    } catch (error) {
      if (downloaded && error instanceof HubError && error.unreachable) return downloaded;
      throw error;
    }
  }
  await assertModelPath(parsed.path);
  return inspectLocal(parsed.path);
}

export async function chooseModelFolder(): Promise<string | null> {
  const window = BrowserWindow.getFocusedWindow();
  const options: Electron.OpenDialogOptions = {
    title: 'Open model folder',
    properties: ['openDirectory'],
  };
  const result = window
    ? await dialog.showOpenDialog(window, options)
    : await dialog.showOpenDialog(options);
  const [folder] = result.filePaths;
  if (result.canceled || !folder) return null;
  await remember(folder);
  return folder;
}

export async function recentModels(): Promise<string[]> {
  return (await store.read()).recent;
}

export async function scanModels(): Promise<{
  workspace: string[];
  cache: { repo: string; path: string }[];
}> {
  const workspace = currentWorkspace();
  const [inWorkspace, cache] = await Promise.all([
    workspace ? findModelFolders(workspace.root) : Promise.resolve([]),
    listCachedModels(),
  ]);
  return { workspace: inWorkspace, cache };
}
