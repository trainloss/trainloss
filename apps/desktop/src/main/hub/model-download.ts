import { constants } from 'node:fs';
import { copyFile, mkdir, rename, rm, symlink, writeFile } from 'node:fs/promises';
import { dirname, join, relative } from 'node:path';
import { modelFiles } from '@shared/model-files';
import { cacheFolder } from '../models/local';
import type { HubClient } from './client';
import type { Plan } from './downloads';
import { isHash, parseFiles, type HubFile } from './files';
import {
  fileSize,
  removeEmptyFolders,
  removeUnfinished,
  waitingPath,
  type RemoteFile,
} from './transfer';

/**
 * Downloads a model into the Hugging Face cache, laid out as the Hugging Face libraries lay
 * it out: contents in `blobs/` by their hash, and a folder for each commit that links to
 * them. A model downloaded here is not downloaded again by Transformers, and the other way
 * round.
 */

interface Place {
  file: HubFile;
  blob: string;
  waiting: string;
  /** Where the commit's folder has it. */
  link: string;
}

function placesOf(folder: string, revision: string, files: readonly HubFile[]): Place[] {
  return files.map((file) => {
    const blob = join(folder, 'blobs', file.etag);
    return {
      file,
      blob,
      waiting: waitingPath(blob),
      link: join(folder, 'snapshots', revision, file.name),
    };
  });
}

/** Where to download a file to: where it already is, or beside the blobs. */
async function targetOf({ file, blob, waiting, link }: Place): Promise<string> {
  for (const path of [link, blob]) {
    if ((await fileSize(path)) === file.size) return path;
  }
  return waiting;
}

/**
 * Makes a commit's folder hold a file. Windows lets only some users make links; without
 * one, the file itself goes into the folder, which the Hugging Face libraries read as well.
 */
async function place({ file, blob, waiting, link }: Place): Promise<void> {
  const arrived = (await fileSize(waiting)) !== null;
  if (arrived) await rename(waiting, blob);
  if ((await fileSize(link)) === file.size) return;
  await mkdir(dirname(link), { recursive: true });
  // A link to a blob that is gone, or half a file.
  await rm(link, { force: true });
  try {
    await symlink(relative(dirname(link), blob), link, 'file');
  } catch {
    if (arrived) await rename(blob, link);
    else await copyFile(blob, link, constants.COPYFILE_FICLONE);
  }
}

export async function planModelDownload(repository: string, client: HubClient): Promise<Plan> {
  const path = repository.split('/').map(encodeURIComponent).join('/');
  const details = await client.json<{ id?: string; sha?: string; siblings?: unknown }>(
    `/api/models/${path}?blobs=true`,
  );
  const revision = details.sha;
  const files = modelFiles(parseFiles(details.siblings));
  if (!files.length) throw new Error(`${repository} has no weights TrainLoss can use`);
  // The cache names folders and files after these.
  if (!isHash(revision) || !files.every(({ etag }) => etag)) {
    throw new Error(`The Hugging Face Hub gave no checksums for ${repository}`);
  }
  const folder = cacheFolder(repository);
  const places = placesOf(folder, revision, files);
  const remote = await Promise.all(
    places.map(async (entry): Promise<RemoteFile> => {
      const { name, size, etag, large } = entry.file;
      return {
        name,
        size,
        url: `/${path}/resolve/${revision}/${name.split('/').map(encodeURIComponent).join('/')}`,
        checksum: { kind: large ? 'sha256' : 'git', value: etag },
        target: await targetOf(entry),
      };
    }),
  );
  return {
    folder,
    files: remote,
    finish: async () => {
      for (const entry of places) await place(entry);
      // Last, so the model's current commit is always one that is whole.
      const reference = join(folder, 'refs', 'main');
      await mkdir(dirname(reference), { recursive: true });
      await writeFile(reference, revision, 'utf8');
      return folder;
    },
  };
}

/** Removes what an unfinished download of a model left in the cache. */
export async function discardModelDownload(repository: string): Promise<void> {
  const folder = cacheFolder(repository);
  const blobs = join(folder, 'blobs');
  await removeUnfinished(blobs);
  await removeEmptyFolders(blobs, folder);
}
