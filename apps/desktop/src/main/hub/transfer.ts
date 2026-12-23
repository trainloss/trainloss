import { createHash, type Hash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdir, open, readdir, rename, rm, rmdir, stat, truncate } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { ARRIVING_SUFFIX, isUnfinishedFile, WAITING_SUFFIX } from '@shared/hub';
import { inWords } from '../file-errors';
import { isInside } from '../paths';
import { HubError, type HubClient } from './client';

/** What a file has to hash to: SHA-256, or the hash Git gives a file with its content. */
export interface Checksum {
  kind: 'sha256' | 'git';
  value: string;
}

export interface RemoteFile {
  /** What messages call it. */
  name: string;
  url: string;
  size: number;
  checksum: Checksum | null;
  /** Where the whole file goes. It is there only once every byte is checked. */
  target: string;
}

export interface TransferOptions {
  signal: AbortSignal;
  /**
   * Called with how many more bytes are here, or fewer than none when some have to be
   * fetched again. `fresh` ones just came over the network; the others were on the disk.
   */
  onBytes(change: number, fresh: boolean): void;
  /** How long to wait before each new attempt; the last one gives up. */
  waits?: readonly number[];
  /** How long a connection may send nothing before it counts as lost. */
  stallMs?: number;
}

const WAITS_MS = [1000, 2000, 5000, 10_000, 20_000];
const STALL_MS = 45_000;

/**
 * A file of a download is written under two other names before it gets its own: one while
 * it arrives, and one once it is whole but others of the same download are not. No other
 * program then takes half a model or half a dataset for a whole one.
 */
export function waitingPath(target: string): string {
  return `${target}${WAITING_SUFFIX}`;
}

/** The unfinished copy of a file, from which an interrupted download goes on. */
export function arrivingPath(target: string): string {
  return `${target}${ARRIVING_SUFFIX}`;
}

/** Removes the files of an unfinished download from a folder. */
export async function removeUnfinished(folder: string): Promise<void> {
  const names = await readdir(folder).catch(() => []);
  for (const name of names.filter(isUnfinishedFile)) await rm(join(folder, name), { force: true });
}

/**
 * Removes `folder` and the folders above it up to `top`, as far as they are empty. `top`
 * is the highest one the download made itself.
 */
export async function removeEmptyFolders(folder: string, top: string): Promise<void> {
  for (let path = folder; isInside(top, path); path = dirname(path)) {
    try {
      await rmdir(path);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') return;
    }
  }
}

export async function fileSize(path: string): Promise<number | null> {
  try {
    const info = await stat(path);
    return info.isFile() ? info.size : null;
  } catch {
    return null;
  }
}

function hasher(file: RemoteFile): Hash | null {
  if (!file.checksum) return null;
  if (file.checksum.kind === 'sha256') return createHash('sha256');
  return createHash('sha1').update(`blob ${file.size}\0`);
}

async function hashFile(path: string, hash: Hash | null): Promise<void> {
  if (!hash) return;
  for await (const chunk of createReadStream(path)) hash.update(chunk as Buffer);
}

/** Worth another try: no answer, a lost connection, a busy server. */
function isPassing(error: unknown): boolean {
  if (!(error instanceof HubError)) return false;
  return error.status === null || error.status === 429 || error.status >= 500;
}

/** What has arrived of a file, and the running hash of it. */
interface Progress {
  bytes: number;
  hash: Hash | null;
}

/** Asks for the rest of a file and adds it to the unfinished copy. */
async function receive(
  client: HubClient,
  file: RemoteFile,
  progress: Progress,
  options: TransferOptions,
): Promise<void> {
  const connection = new AbortController();
  const response = await client.open(file.url, {
    headers: progress.bytes ? { Range: `bytes=${progress.bytes}-` } : {},
    signal: AbortSignal.any([options.signal, connection.signal]),
  });
  if (progress.bytes && response.status !== 206) {
    // The server sends the whole file again.
    options.onBytes(-progress.bytes, false);
    progress.bytes = 0;
    progress.hash = hasher(file);
  }
  const reader = response.body?.getReader();
  if (!reader) throw new HubError(`${file.name} arrived empty`, null);
  const lost = (cause?: unknown) =>
    new HubError(`The connection was lost while downloading ${file.name}`, null, null, { cause });
  const next = async () => {
    const stalled = setTimeout(() => connection.abort(), options.stallMs ?? STALL_MS);
    try {
      return await reader.read();
    } catch (error) {
      throw options.signal.aborted ? error : lost(error);
    } finally {
      clearTimeout(stalled);
    }
  };

  const handle = await open(arrivingPath(file.target), progress.bytes ? 'r+' : 'w');
  try {
    // More than there should be is not the file; the caller starts over.
    for (let part = await next(); !part.done && progress.bytes <= file.size; part = await next()) {
      const { value } = part;
      await handle.write(value, 0, value.byteLength, progress.bytes);
      progress.hash?.update(value);
      progress.bytes += value.byteLength;
      options.onBytes(value.byteLength, true);
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    await handle.close();
  }
  if (progress.bytes < file.size) throw lost();
}

/** What an earlier attempt left, read through the hash so the rest can follow it. */
async function resume(file: RemoteFile, options: TransferOptions): Promise<Progress> {
  const partial = arrivingPath(file.target);
  const bytes = (await fileSize(partial)) ?? 0;
  const hash = hasher(file);
  if (!bytes) return { bytes: 0, hash };
  if (bytes > file.size) {
    await truncate(partial, 0);
    return { bytes: 0, hash };
  }
  await hashFile(partial, hash);
  options.signal.throwIfAborted();
  options.onBytes(bytes, false);
  return { bytes, hash };
}

/**
 * Downloads a file, going on from what an earlier attempt left and trying again when the
 * connection drops. The file appears at its place only after its size and hash are right.
 */
export async function transfer(
  client: HubClient,
  file: RemoteFile,
  options: TransferOptions,
): Promise<void> {
  if ((await fileSize(file.target)) === file.size) {
    options.onBytes(file.size, false);
    return;
  }
  await inWords(file.name, async () => {
    await mkdir(dirname(file.target), { recursive: true });
    const waits = options.waits ?? WAITS_MS;
    let progress = await resume(file, options);
    let failures = 0;
    let damaged = false;
    for (;;) {
      const before = progress.bytes;
      try {
        // An empty file has nothing to ask for, but it still has to be made.
        if (progress.bytes < file.size || !file.size)
          await receive(client, file, progress, options);
      } catch (error) {
        options.signal.throwIfAborted();
        if (progress.bytes > before) failures = 0;
        const wait = waits[failures];
        if (!isPassing(error) || wait === undefined) throw error;
        failures += 1;
        await sleep(wait, undefined, { signal: options.signal });
        continue;
      }
      const whole = progress.bytes === file.size;
      if (whole && (!progress.hash || progress.hash.digest('hex') === file.checksum?.value)) break;
      // Something changed the bytes on the way or on the disk. One fresh copy settles it.
      await rm(arrivingPath(file.target), { force: true });
      options.onBytes(-progress.bytes, false);
      if (damaged)
        throw new Error(
          `${file.name} does not match what the Hugging Face Hub lists. Try again later`,
        );
      damaged = true;
      progress = { bytes: 0, hash: hasher(file) };
    }
    await rename(arrivingPath(file.target), file.target);
  });
}

/** Downloads several files, a few at once. The first failure stops the others. */
export async function transferAll(
  client: HubClient,
  files: readonly RemoteFile[],
  options: TransferOptions,
  atOnce = 3,
): Promise<void> {
  const failure = new AbortController();
  const signal = AbortSignal.any([options.signal, failure.signal]);
  const waiting = [...files];
  const work = async () => {
    for (let file = waiting.shift(); file; file = waiting.shift()) {
      await transfer(client, file, { ...options, signal });
    }
  };
  const lanes = Array.from({ length: Math.min(atOnce, files.length) }, () =>
    work().catch((error: unknown) => {
      if (!failure.signal.aborted) failure.abort(error);
      throw error;
    }),
  );
  await Promise.allSettled(lanes);
  options.signal.throwIfAborted();
  if (failure.signal.aborted) throw failure.signal.reason;
}
