import { createHash } from 'node:crypto';
import { mkdir, readdir, readFile, rename, rm, stat, utimes, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { app } from 'electron';
import type { PassCacheKey } from '@shared/ipc';

/** The most the stored passes take on disk; the least recently used go first. */
const LIMIT_BYTES = 512 * 1024 * 1024;
const MAX_KEY = 64 * 1024;
const MAX_VALUE = 64 * 1024 * 1024;
/** Files whose size and modification time stand for a local model's weights. */
const MODEL_FILE = /\.(safetensors|bin|pt|pth|json|model|txt)$/i;

let folder: string | null = null;
let pruning: Promise<void> | null = null;

function cacheFolder(): string {
  folder ??= join(app.getPath('userData'), 'pass-cache');
  return folder;
}

function checkKey(key: unknown): PassCacheKey {
  const value = key as Partial<PassCacheKey> | null;
  if (
    !value ||
    typeof value.key !== 'string' ||
    value.key.length === 0 ||
    value.key.length > MAX_KEY ||
    (value.files !== null && typeof value.files !== 'string')
  ) {
    throw new Error('Not a pass cache key');
  }
  return { key: value.key, files: value.files ?? null };
}

/**
 * The sizes and modification times of a local model's files, so a model trained again in
 * place never reads the passes of the one before.
 */
async function fingerprint(path: string): Promise<string> {
  try {
    const info = await stat(path);
    if (!info.isDirectory()) return `${info.size}:${info.mtimeMs}`;
    const names = (await readdir(path)).filter((name) => MODEL_FILE.test(name)).sort();
    const parts = await Promise.all(
      names.map(async (name) => {
        const file = await stat(join(path, name));
        return `${name}:${file.size}:${file.mtimeMs}`;
      }),
    );
    return parts.join('|');
  } catch {
    // A model that cannot be read has no passes to share.
    return `missing:${Date.now()}`;
  }
}

async function fileFor(key: unknown): Promise<string> {
  const checked = checkKey(key);
  const files = checked.files ? await fingerprint(checked.files) : '';
  const hash = createHash('sha256').update(checked.key).update('\u0000').update(files);
  return join(cacheFolder(), `${hash.digest('hex')}.json`);
}

/** A stored pass or detail, or null. Reading one marks it as recently used. */
export async function getCachedPass(key: unknown): Promise<string | null> {
  const file = await fileFor(key);
  try {
    const value = await readFile(file, 'utf8');
    const now = new Date();
    await utimes(file, now, now).catch(() => undefined);
    return value;
  } catch {
    return null;
  }
}

/** Stores a pass or detail, then trims the oldest when the store is over its limit. */
export async function putCachedPass(key: unknown, value: unknown): Promise<void> {
  if (typeof value !== 'string' || value.length > MAX_VALUE) {
    throw new Error('Not a pass to store');
  }
  const file = await fileFor(key);
  await mkdir(cacheFolder(), { recursive: true });
  // Written beside it first, so a reader never sees half a file.
  const partial = `${file}.${process.pid}.partial`;
  await writeFile(partial, value, 'utf8');
  await rename(partial, file);
  pruning ??= trimPassCache().finally(() => {
    pruning = null;
  });
}

/** Removes the least recently used passes until the store is well under `limit` bytes. */
export async function trimPassCache(limit = LIMIT_BYTES): Promise<void> {
  const root = cacheFolder();
  const names = await readdir(root).catch(() => [] as string[]);
  const entries = (
    await Promise.all(
      names
        .filter((name) => name.endsWith('.json'))
        .map(async (name) => {
          try {
            const info = await stat(join(root, name));
            return { path: join(root, name), size: info.size, used: info.mtimeMs };
          } catch {
            return null;
          }
        }),
    )
  ).filter((entry) => entry !== null);
  let total = entries.reduce((sum, entry) => sum + entry.size, 0);
  if (total <= limit) return;
  entries.sort((a, b) => a.used - b.used);
  for (const entry of entries) {
    if (total <= limit * 0.8) break;
    await rm(entry.path, { force: true });
    total -= entry.size;
  }
}
