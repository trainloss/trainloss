import { readdir, rename, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, join } from 'node:path';
import {
  licenseName,
  type DownloadedSplit,
  type HubDatasetDetails,
  type SubsetFiles,
} from '@shared/hub';
import type { HubClient } from './client';
import type { DownloadRequest, Plan } from './downloads';
import { readCard, readDatasetDetails } from './index';
import {
  fileSize,
  removeEmptyFolders,
  removeUnfinished,
  waitingPath,
  type RemoteFile,
} from './transfer';

type DatasetRequest = Extract<DownloadRequest, { kind: 'dataset' }>;

/** The branch of every dataset where the Hub keeps it as Parquet, whatever it was made in. */
const PARQUET_BRANCH = 'refs%2Fconvert%2Fparquet';

interface ParquetFile {
  split: string;
  /** Its path in the branch. */
  path: string;
  size: number;
}

/** The Parquet files of a subset, in order. */
async function parquetFiles(
  dataset: string,
  subset: string,
  client: HubClient,
): Promise<ParquetFile[]> {
  const params = new URLSearchParams({ dataset, config: subset });
  const { parquet_files: files = [] } = await client.json<{
    parquet_files?: { split?: string; url?: string; size?: number }[];
  }>(`${client.rowsEndpoint}/parquet?${params}`);
  return files.flatMap(({ split, url, size }) => {
    const [, path] = (url ?? '').split(`/resolve/${PARQUET_BRANCH}/`);
    return split && path ? [{ split, path: decodeURIComponent(path), size: size ?? 0 }] : [];
  });
}

function bySplit(files: ParquetFile[]): Map<string, ParquetFile[]> {
  const splits = new Map<string, ParquetFile[]>();
  for (const file of files) splits.set(file.split, [...(splits.get(file.split) ?? []), file]);
  return splits;
}

/** The files a download can take of each split, with their sizes. */
export async function readSubsetFiles(
  dataset: string,
  subset: string,
  client: HubClient,
): Promise<SubsetFiles> {
  const splits = bySplit(await parquetFiles(dataset, subset, client));
  return {
    splits: [...splits].map(([name, files]) => ({ name, files: files.map(({ size }) => size) })),
  };
}

/** The hashes of files in the Parquet branch, for checking them as they arrive. */
async function checksums(
  dataset: string,
  paths: string[],
  client: HubClient,
): Promise<Map<string, string>> {
  const found = new Map<string, string>();
  for (let start = 0; start < paths.length; start += 100) {
    const response = await client.open(
      `/api/datasets/${repositoryPath(dataset)}/paths-info/${PARQUET_BRANCH}`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ paths: paths.slice(start, start + 100), expand: false }),
      },
    );
    const entries = (await response.json()) as { path: string; lfs?: { oid?: string } }[];
    for (const { path, lfs } of entries) if (lfs?.oid) found.set(path, lfs.oid);
  }
  return found;
}

function repositoryPath(id: string): string {
  return id.split('/').map(encodeURIComponent).join('/');
}

/** A name from the Hub as a file or folder name that every system takes. */
export function safeName(name: string): string {
  const plain = name
    // eslint-disable-next-line no-control-regex
    .replace(/[<>:"/\\|?*\u0000-\u001f]+/g, '-')
    .replace(/^\.+|[. ]+$/g, '');
  return /^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$/i.test(plain) || !plain ? `_${plain}` : plain;
}

/**
 * Names the files of a split so that the Hugging Face libraries and the training scripts
 * read them in order: `train.parquet`, or `train-00000-of-00004.parquet` and so on.
 */
export function splitFileName(split: string, index: number, count: number): string {
  const name = safeName(split);
  if (count === 1) return `${name}.parquet`;
  const digits = (value: number) => String(value).padStart(5, '0');
  return `${name}-${digits(index)}-of-${digits(count)}.parquet`;
}

async function isEmptyOrMissing(folder: string): Promise<boolean> {
  try {
    return (await readdir(folder)).length === 0;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'ENOENT';
  }
}

/** The first of name, name-2, name-3 and so on in `parent` that nothing uses yet. */
export async function freeDatasetFolder(parent: string, repository: string): Promise<string> {
  const name = safeName(basename(repository));
  let folder = join(parent, name);
  for (let n = 2; !(await isEmptyOrMissing(folder)); n += 1) folder = join(parent, `${name}-${n}`);
  return folder;
}

/** The highest folder on the way to `folder` that is not there yet, or null when all are. */
export async function firstMissingFolder(folder: string): Promise<string | null> {
  let missing: string | null = null;
  for (let path = folder; ; path = dirname(path)) {
    const there = await stat(path).then(
      () => true,
      () => false,
    );
    if (there || dirname(path) === path) return missing;
    missing = path;
  }
}

const KEEP_OUT_OF_GIT = `# Downloaded by TrainLoss, and too large for most Git servers.
# Delete this file to commit the data anyway.
*
`;

/** The README of a downloaded dataset: where it is from, its license, and its own card. */
function readme(
  request: DatasetRequest,
  details: HubDatasetDetails | null,
  card: string | null,
  taken: readonly DownloadedSplit[],
  date: Date,
  endpoint: string,
): string {
  const splits = taken.map(({ name, files, of }) =>
    files < of ? `${name} (${files} of ${of} files)` : name,
  );
  const facts = [
    `Source: ${endpoint}/datasets/${request.repository}`,
    ...(details?.license ? [`License: ${licenseName(details.license)}`] : []),
    ...((details?.subsets.length ?? 0) > 1 ? [`Subset: ${request.subset}`] : []),
    `Splits: ${splits.join(', ')}`,
    `Downloaded: ${date.toISOString().slice(0, 10)}`,
  ];
  const own = card ? `\n## Dataset card\n\n${card}\n` : '';
  return `# ${request.repository}\n\n${facts.map((fact) => `- ${fact}`).join('\n')}\n${own}`;
}

export interface DatasetPlanOptions {
  /** Whether a folder is in the open project, whose Git repository the data should stay out of. */
  inProject(folder: string): boolean;
  /** Remembers a finished download. Gives every split its folder holds, earlier ones included. */
  record(request: DatasetRequest, splits: DownloadedSplit[]): Promise<readonly DownloadedSplit[]>;
}

export async function planDatasetDownload(
  request: DatasetRequest,
  client: HubClient,
  { inProject, record }: DatasetPlanOptions,
): Promise<Plan> {
  const { repository, subset, folder } = request;
  const available = bySplit(await parquetFiles(repository, subset, client));
  const taken = request.splits.flatMap(({ name, files }) => {
    const all = available.get(name) ?? [];
    const chosen = files === null ? all : all.slice(0, files);
    return chosen.length ? [{ name, all, chosen }] : [];
  });
  if (!taken.length) throw new Error(`${repository} has no files to download`);
  const hashes = await checksums(
    repository,
    taken.flatMap(({ chosen }) => chosen.map(({ path }) => path)),
    client,
  );

  const finals: string[] = [];
  const files: RemoteFile[] = [];
  for (const { name, all, chosen } of taken) {
    for (const [index, { path, size }] of chosen.entries()) {
      const file = splitFileName(name, index, all.length);
      const final = join(folder, file);
      const hash = hashes.get(path);
      finals.push(final);
      files.push({
        name: file,
        size,
        url: `/datasets/${repositoryPath(repository)}/resolve/${PARQUET_BRANCH}/${path
          .split('/')
          .map(encodeURIComponent)
          .join('/')}`,
        checksum: hash ? { kind: 'sha256', value: hash } : null,
        target: (await fileSize(final)) === size ? final : waitingPath(final),
      });
    }
  }
  return {
    folder,
    files,
    finish: async () => {
      // The files are here already. A card that cannot be read must not lose them.
      const details = await readDatasetDetails(repository, client).catch(() => null);
      const card = details
        ? await readCard('dataset', repository, details.revision, client).catch(() => null)
        : null;
      for (const [index, final] of finals.entries()) {
        const { target } = files[index]!;
        if (target !== final) await rename(target, final);
      }
      const splits = await record(
        request,
        taken.map(({ name, all, chosen }) => ({ name, files: chosen.length, of: all.length })),
      );
      await writeFile(
        join(folder, 'README.md'),
        readme(request, details, card, splits, new Date(), client.endpoint),
        'utf8',
      );
      if (inProject(folder)) {
        await writeFile(join(folder, '.gitignore'), KEEP_OUT_OF_GIT, { flag: 'wx' }).catch(
          () => undefined,
        );
      }
      return folder;
    },
  };
}

/** Removes what an unfinished download of a dataset left in its folder. */
export async function discardDatasetDownload({ folder, made }: DatasetRequest): Promise<void> {
  await removeUnfinished(folder);
  if (made) await removeEmptyFolders(folder, made);
}
