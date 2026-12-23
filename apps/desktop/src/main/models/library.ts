import { readdir, stat } from 'node:fs/promises';
import { basename, dirname, join, relative } from 'node:path';
import type { LocalModel } from '@shared/hub';
import { parametersOf, weightSize } from '@shared/model-files';
import { hubSource, REPO_PATTERN, type ModelInfo } from '@shared/models';
import { currentWorkspace } from '../workspace';
import { recentModels, scanModels } from './index';
import { cacheRepoName, inspectLocal, resolveCacheSnapshot } from './local';

/** Models read at the same time. */
const AT_ONCE = 8;

interface About {
  type: string | null;
  parameters: number | null;
  bytes: number;
}

/** What was read of each model, with the state of its files then. */
const known = new Map<string, { state: string; about: About }>();

/** The sizes and times of a model's files, so one that was trained on is read again. */
async function stateOf(folder: string): Promise<string> {
  const names = (await readdir(folder)).filter((name) =>
    /\.safetensors$|\.bin$|^config\.json$/.test(name),
  );
  const files = await Promise.all(names.map((name) => stat(join(folder, name))));
  return files.map(({ size, mtimeMs }, index) => `${names[index]} ${size} ${mtimeMs}`).join('\n');
}

function summarize(info: ModelInfo): About {
  const type = info.config?.['model_type'];
  const stored = info.tensors.reduce(
    (sum, tensor) => sum + tensor.shape.reduce((count, size) => count * size, 1),
    0,
  );
  return {
    type: typeof type === 'string' ? type : null,
    parameters: parametersOf(info.config, stored || null),
    bytes: weightSize(info.files),
  };
}

async function describe(path: string): Promise<About | null> {
  try {
    const folder = (await stat(path)).isFile() ? dirname(path) : await resolveCacheSnapshot(path);
    const state = await stateOf(folder);
    const before = known.get(path);
    if (before?.state === state) return before.about;
    const about = summarize(await inspectLocal(path));
    known.set(path, { state, about });
    return about;
  } catch {
    // Moved, deleted or damaged since it was listed.
    return null;
  }
}

/** Every model on this computer that TrainLoss knows of, each once. */
export async function modelLibrary(): Promise<LocalModel[]> {
  const [{ workspace, cache }, recent] = await Promise.all([scanModels(), recentModels()]);
  const root = currentWorkspace()?.root ?? '';
  const places: Pick<LocalModel, 'source' | 'path' | 'name' | 'place' | 'repository'>[] = [
    ...workspace.map((path) => ({
      source: path,
      path,
      name: relative(root, path).replaceAll('\\', '/') || basename(path),
      place: 'project' as const,
      repository: null,
    })),
    ...cache.map(({ repo, path }) => ({
      // A downloaded model opens as the one on the Hub that it is.
      source: REPO_PATTERN.test(repo) ? hubSource(repo) : path,
      path,
      name: repo,
      place: 'cache' as const,
      repository: repo,
    })),
    ...recent.map((path) => ({
      source: path,
      path,
      name: cacheRepoName(path) ?? basename(path),
      place: 'recent' as const,
      repository: cacheRepoName(path),
    })),
  ];
  const seen = new Set<string>();
  const once = places.filter(({ path }) => !seen.has(path) && seen.add(path));
  const models: LocalModel[] = [];
  for (let start = 0; start < once.length; start += AT_ONCE) {
    const batch = once.slice(start, start + AT_ONCE);
    const found = await Promise.all(batch.map(({ path }) => describe(path)));
    batch.forEach((place, index) => {
      const about = found[index];
      if (about) models.push({ ...place, ...about });
    });
  }
  return models;
}
