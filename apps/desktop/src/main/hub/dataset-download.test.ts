import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it, vi } from 'vitest';
import type { DownloadedSplit } from '@shared/hub';
import { bytes, fakeHub, ROWS, serveFile, sha256 } from './fake-hub';
import { transferAll } from './transfer';

vi.mock('electron', () => ({ app: { getPath: () => tmpdir() }, net: {}, safeStorage: {} }));

const {
  discardDatasetDownload,
  firstMissingFolder,
  freeDatasetFolder,
  planDatasetDownload,
  readSubsetFiles,
  safeName,
  splitFileName,
} = await import('./dataset-download');

const root = await mkdtemp(join(tmpdir(), 'trainloss-datasets-'));
afterAll(() => rm(root, { recursive: true, force: true }));

const BRANCH = 'refs%2Fconvert%2Fparquet';
const parts = ['one', 'two', 'three'].map((text) => bytes(`PAR1 ${text}`));
const check = bytes('PAR1 check');

function hub() {
  const file = (split: string, index: number, content: Uint8Array) => ({
    split,
    url: `https://hub.test/datasets/a/stories/resolve/${BRANCH}/default/${split}/000${index}.parquet`,
    size: content.byteLength,
  });
  const listing = [
    ...parts.map((content, index) => file('train', index, content)),
    file('validation', 0, check),
  ];
  const hashes = [
    ...parts.map((content, index) => ({
      path: `default/train/000${index}.parquet`,
      lfs: { oid: sha256(content) },
    })),
    { path: 'default/validation/0000.parquet', lfs: { oid: sha256(check) } },
  ];
  return fakeHub({
    [`${ROWS}/parquet`]: { parquet_files: listing },
    [`${ROWS}/size`]: {
      size: {
        dataset: { num_rows: 4 },
        splits: [{ config: 'default', split: 'train', num_rows: 3, num_bytes_parquet_files: 27 }],
      },
    },
    [`/api/datasets/a/stories/paths-info/${BRANCH}`]: hashes,
    '/api/datasets/a/stories': { id: 'a/stories', sha: 'c0ffee', tags: ['license:cc-by-4.0'] },
    '/datasets/a/stories/resolve/c0ffee/README.md':
      '---\nlicense: cc-by-4.0\nconfigs:\n- data_files: x\n---\n\n# Stories\n\nShort ones.\n',
    ...Object.fromEntries(
      parts.map((content, index) => [
        `/datasets/a/stories/resolve/${BRANCH}/default/train/000${index}.parquet`,
        serveFile(content),
      ]),
    ),
    [`/datasets/a/stories/resolve/${BRANCH}/default/validation/0000.parquet`]: serveFile(check),
  });
}

const request = (folder: string, splits: { name: string; files: number | null }[]) => ({
  kind: 'dataset' as const,
  repository: 'a/stories',
  subset: 'default',
  splits,
  folder,
  made: null,
});

async function download(
  folder: string,
  splits: { name: string; files: number | null }[],
  options: { inProject?: boolean; earlier?: DownloadedSplit[] } = {},
) {
  const { client, asked } = hub();
  const plan = await planDatasetDownload(request(folder, splits), client, {
    inProject: () => options.inProject ?? true,
    record: async (_request, taken) => [...taken, ...(options.earlier ?? [])],
  });
  const sent = { signal: new AbortController().signal, onBytes: () => undefined };
  await transferAll(client, plan.files, sent);
  const before = await readdir(folder);
  await plan.finish();
  return { asked, before };
}

describe('a dataset download', () => {
  it('names its files for the training scripts, with a README that says where they are from', async () => {
    const folder = join(root, 'all');
    const { before } = await download(folder, [
      { name: 'train', files: null },
      { name: 'validation', files: null },
    ]);
    // Nothing looks like data until all of it is there.
    expect(before.every((name) => name.endsWith('.trainloss'))).toBe(true);
    expect((await readdir(folder)).sort()).toEqual([
      '.gitignore',
      'README.md',
      'train-00000-of-00003.parquet',
      'train-00001-of-00003.parquet',
      'train-00002-of-00003.parquet',
      'validation.parquet',
    ]);
    expect(new Uint8Array(await readFile(join(folder, 'train-00001-of-00003.parquet')))).toEqual(
      parts[1],
    );
    const text = await readFile(join(folder, 'README.md'), 'utf8');
    expect(text).toMatch(/^# a\/stories\n\n- Source: https:\/\/hub\.test\/datasets\/a\/stories\n/);
    expect(text).toContain('- License: CC BY 4.0\n- Splits: train, validation\n');
    expect(text).toContain('## Dataset card\n\n# Stories\n\nShort ones.');
    // The card's own list of files would not match these.
    expect(text).not.toContain('data_files');
    expect(await readFile(join(folder, '.gitignore'), 'utf8')).toMatch(/\n\*\n$/);
  });

  it('takes only the first files of a split when asked to', async () => {
    const folder = join(root, 'some');
    await download(folder, [{ name: 'train', files: 2 }], { inProject: false });
    expect((await readdir(folder)).sort()).toEqual([
      'README.md',
      'train-00000-of-00003.parquet',
      'train-00001-of-00003.parquet',
    ]);
    expect(await readFile(join(folder, 'README.md'), 'utf8')).toContain(
      '- Splits: train (2 of 3 files)\n',
    );
    // Asking for all of it later fetches what is missing, and keeps the others.
    const { asked } = await download(folder, [{ name: 'train', files: null }], {
      earlier: [{ name: 'validation', files: 1, of: 1 }],
    });
    expect(asked.filter(({ url }) => url.endsWith('.parquet'))).toHaveLength(1);
    expect(await readFile(join(folder, 'README.md'), 'utf8')).toContain(
      '- Splits: train, validation\n',
    );
  });

  it('lists what can be taken before anything is', async () => {
    expect(await readSubsetFiles('a/stories', 'default', hub().client)).toEqual({
      splits: [
        { name: 'train', files: parts.map((content) => content.byteLength) },
        { name: 'validation', files: [check.byteLength] },
      ],
    });
  });

  it('says so when a split has no files', async () => {
    const { client } = hub();
    const options = { inProject: () => true, record: async () => [] };
    await expect(
      planDatasetDownload(
        request(join(root, 'x'), [{ name: 'test', files: null }]),
        client,
        options,
      ),
    ).rejects.toThrow('a/stories has no files to download');
  });
});

describe('the folder of a dataset', () => {
  it('is named after it, unless something else has the name', async () => {
    const parent = join(root, 'project');
    expect(await freeDatasetFolder(parent, 'a/stories')).toBe(join(parent, 'stories'));
    expect(await firstMissingFolder(join(parent, 'stories'))).toBe(parent);
    // An empty folder is free.
    await mkdir(join(parent, 'stories'), { recursive: true });
    expect(await freeDatasetFolder(parent, 'a/stories')).toBe(join(parent, 'stories'));
    expect(await firstMissingFolder(join(parent, 'stories'))).toBeNull();
    await writeFile(join(parent, 'stories', 'mine.txt'), 'x');
    expect(await freeDatasetFolder(parent, 'a/stories')).toBe(join(parent, 'stories-2'));
  });

  it('goes again when the download is cancelled, if the download made it', async () => {
    const made = join(root, 'cancelled');
    const folder = join(made, 'data', 'stories');
    await mkdir(folder, { recursive: true });
    await writeFile(join(folder, 'train.parquet.trainloss.incomplete'), 'half');
    await discardDatasetDownload({ ...request(folder, []), made: join(made, 'data') });
    expect(await readdir(made)).toEqual([]);
  });
});

describe('names from the Hub', () => {
  it('become file names every system takes', () => {
    expect(safeName('20231101.en')).toBe('20231101.en');
    expect(safeName('a/b:c?')).toBe('a-b-c-');
    expect(safeName('..')).toBe('_');
    expect(safeName('nul')).toBe('_nul');
    expect(safeName('ends. ')).toBe('ends');
    expect(splitFileName('train', 0, 1)).toBe('train.parquet');
    expect(splitFileName('train', 12, 130)).toBe('train-00012-of-00130.parquet');
  });
});
