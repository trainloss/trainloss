import { readdir, readFile, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { weightFiles as weightsIn } from '@shared/model-files';
import { cacheFolderRepo, type ModelFile, type ModelInfo, type ModelTensor } from '@shared/models';
import { readLocalHeader } from './safetensors';

const MAX_CONFIG_BYTES = 5 * 1024 * 1024;
export const SKIP_DIRS = new Set([
  'node_modules',
  '.git',
  '.venv',
  'venv',
  '__pycache__',
  '.mypy_cache',
  '.pytest_cache',
  '.ipynb_checkpoints',
]);

/** Where the Hugging Face libraries keep downloaded repositories. */
export function huggingFaceCache(): string {
  if (process.env['HF_HUB_CACHE']) return process.env['HF_HUB_CACHE'];
  const home = process.env['HF_HOME'] ?? join(homedir(), '.cache', 'huggingface');
  return join(home, 'hub');
}

/** The cache's folder for a model repository. */
export function cacheFolder(repo: string): string {
  return join(huggingFaceCache(), `models--${repo.split('/').join('--')}`);
}

async function isDirectory(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isDirectory();
  } catch {
    return false;
  }
}

/**
 * A cache folder such as `models--gpt2` holds one folder per downloaded commit. This
 * picks the commit that `refs/main` points to, or the newest one.
 */
export async function resolveCacheSnapshot(folder: string): Promise<string> {
  const snapshots = join(folder, 'snapshots');
  if (!(await isDirectory(snapshots))) return folder;
  try {
    const main = (await readFile(join(folder, 'refs', 'main'), 'utf8')).trim();
    if (main && (await isDirectory(join(snapshots, main)))) return join(snapshots, main);
  } catch {
    // No refs/main; fall through to the newest snapshot.
  }
  const entries = await readdir(snapshots, { withFileTypes: true });
  const dated = await Promise.all(
    entries
      .filter((entry) => entry.isDirectory())
      .map(async (entry) => ({
        path: join(snapshots, entry.name),
        mtime: (await stat(join(snapshots, entry.name))).mtimeMs,
      })),
  );
  dated.sort((a, b) => b.mtime - a.mtime);
  return dated[0]?.path ?? folder;
}

/** `models--org--name` becomes `org/name`. */
export function cacheRepoName(folder: string): string | null {
  return cacheFolderRepo(basename(folder));
}

async function readJson(path: string): Promise<Record<string, unknown> | null> {
  try {
    if ((await stat(path)).size > MAX_CONFIG_BYTES) return null;
    return JSON.parse(await readFile(path, 'utf8')) as Record<string, unknown>;
  } catch {
    return null;
  }
}

export async function inspectLocal(path: string): Promise<ModelInfo> {
  const info = await stat(path);
  let folder: string;
  let weightFiles: string[];

  if (info.isFile()) {
    if (!path.endsWith('.safetensors')) throw new Error('Only safetensors files can be inspected');
    folder = dirname(path);
    weightFiles = [basename(path)];
  } else {
    folder = await resolveCacheSnapshot(path);
    const index = await readJson(join(folder, 'model.safetensors.index.json'));
    const weightMap = index?.['weight_map'] as Record<string, string> | undefined;
    if (weightMap) {
      weightFiles = [...new Set(Object.values(weightMap))];
    } else {
      const entries = await readdir(folder, { withFileTypes: true });
      // A Hugging Face cache links each file of a snapshot to a blob stored elsewhere.
      weightFiles = entries
        .filter(
          (entry) =>
            (entry.isFile() || entry.isSymbolicLink()) && entry.name.endsWith('.safetensors'),
        )
        .map((entry) => entry.name)
        .sort();
    }
  }

  const entries = await readdir(folder, { withFileTypes: true });
  const files: ModelFile[] = await Promise.all(
    entries
      .filter((entry) => entry.isFile() || entry.isSymbolicLink())
      .map(async (entry) => ({
        name: entry.name,
        size: (await stat(join(folder, entry.name))).size,
      })),
  );
  const names = new Set(files.map((file) => file.name));

  const tensors: ModelTensor[] = [];
  for (const file of weightFiles) {
    const header = await readLocalHeader(join(folder, file));
    for (const { name, dtype, shape } of header.tensors) tensors.push({ name, dtype, shape, file });
  }

  return {
    source: path,
    name: cacheRepoName(path) ?? basename(info.isFile() ? path : folder),
    path: folder,
    config: names.has('config.json') ? await readJson(join(folder, 'config.json')) : null,
    tensors,
    files,
    hasTokenizer: ['tokenizer.json', 'tokenizer.model', 'vocab.json'].some((name) =>
      names.has(name),
    ),
    revision: null,
  };
}

/** Finds folders under `root` that contain safetensors files. */
export async function findModelFolders(root: string, maxDepth = 5, limit = 200): Promise<string[]> {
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
    if (entries.some((entry) => entry.isFile() && entry.name.endsWith('.safetensors'))) {
      found.push(folder);
    }
    if (depth >= maxDepth) return;
    for (const entry of entries) {
      if (entry.isDirectory() && !SKIP_DIRS.has(entry.name) && !entry.name.startsWith('.')) {
        await walk(join(folder, entry.name), depth + 1);
      }
    }
  };
  await walk(root, 0);
  return found;
}

/** Lists repositories in the Hugging Face cache whose weights are there. */
export async function listCachedModels(): Promise<{ repo: string; path: string }[]> {
  const cache = huggingFaceCache();
  let entries;
  try {
    entries = await readdir(cache, { withFileTypes: true });
  } catch {
    return [];
  }
  const models = [];
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith('models--')) continue;
    const path = join(cache, entry.name);
    const snapshot = await resolveCacheSnapshot(path);
    try {
      const files = await readdir(snapshot);
      const weights = weightsIn(files.map((name) => ({ name, size: 0 })));
      if (weights?.kind === 'safetensors' || (weights && files.includes('config.json'))) {
        models.push({ repo: cacheRepoName(path) ?? entry.name, path });
      }
    } catch {
      // Unreadable snapshot; skip it.
    }
  }
  return models.sort((a, b) => a.repo.localeCompare(b.repo));
}
