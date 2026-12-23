import type * as FileSystem from 'node:fs/promises';
import {
  mkdir,
  mkdtemp,
  readdir,
  readFile,
  readlink,
  rm,
  symlink,
  writeFile,
} from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { bytes, fakeHub, gitHash, listed, serveFile, sha256 } from './fake-hub';
import { transferAll } from './transfer';

const root = await mkdtemp(join(tmpdir(), 'trainloss-cache-'));
afterAll(() => rm(root, { recursive: true, force: true }));

// Windows refuses links to most users. This stands in for either kind of system.
let links = true;
vi.mock('node:fs/promises', async (original) => {
  const real = await original<typeof FileSystem>();
  return {
    ...real,
    symlink: async (...args: Parameters<typeof real.symlink>) => {
      if (links) return real.symlink(...args);
      throw Object.assign(new Error('operation not permitted, symlink'), { code: 'EPERM' });
    },
  };
});

const { discardModelDownload, planModelDownload } = await import('./model-download');
const { listCachedModels, inspectLocal } = await import('../models/local');

/** Whether this computer lets the tests make links at all. */
const canLink = await symlink('nowhere', join(root, 'probe'), 'file').then(
  () => true,
  () => false,
);

const CONFIG = bytes('{"model_type":"llama"}');
/** An empty safetensors file: the length of a header, and the header. */
const WEIGHTS = new Uint8Array([2, 0, 0, 0, 0, 0, 0, 0, ...bytes('{}')]);
const SHA = '93efa2f097d58c2a74874c7e644dbc9b0cee75a2';

function hub(revision = SHA, weights = WEIGHTS) {
  return fakeHub({
    '/api/models/a/b': {
      id: 'a/b',
      sha: revision,
      siblings: [
        listed('.gitattributes', bytes('x')),
        listed('config.json', CONFIG),
        listed('model.safetensors', weights, true),
      ],
    },
    [`/a/b/resolve/${revision}/config.json`]: serveFile(CONFIG),
    [`/a/b/resolve/${revision}/model.safetensors`]: serveFile(weights),
  });
}

async function download({ client, asked }: ReturnType<typeof hub>) {
  const plan = await planModelDownload('a/b', client);
  await transferAll(client, plan.files, {
    signal: new AbortController().signal,
    onBytes: () => undefined,
  });
  return { plan, path: await plan.finish(), asked };
}

let caches = 0;
let cache = '';
beforeEach(() => {
  links = true;
  cache = join(root, `cache-${(caches += 1)}`);
  vi.stubEnv('HF_HUB_CACHE', cache);
});

describe.each([
  ['with links', true],
  ['without links', false],
])('a model downloaded into the cache %s', (_name, allowed) => {
  it.skipIf(allowed && !canLink)('is laid out as the Hugging Face libraries expect', async () => {
    links = allowed;
    const { path } = await download(hub());
    const snapshot = join(path, 'snapshots', SHA);
    expect(path).toBe(join(cache, 'models--a--b'));
    expect(await readFile(join(path, 'refs', 'main'), 'utf8')).toBe(SHA);
    expect((await readdir(snapshot)).sort()).toEqual(['config.json', 'model.safetensors']);
    expect(new Uint8Array(await readFile(join(snapshot, 'model.safetensors')))).toEqual(WEIGHTS);
    if (allowed) {
      expect((await readdir(join(path, 'blobs'))).sort()).toEqual(
        [gitHash(CONFIG), sha256(WEIGHTS)].sort(),
      );
      const link = await readlink(join(snapshot, 'model.safetensors'));
      expect(link.replaceAll('\\', '/')).toBe(`../../blobs/${sha256(WEIGHTS)}`);
    } else {
      // Moved into the snapshot, so nothing is on the disk twice.
      expect(await readdir(join(path, 'blobs'))).toEqual([]);
    }
    // The rest of the app finds it there.
    expect(await listCachedModels()).toEqual([{ repo: 'a/b', path }]);
    expect((await inspectLocal(path)).config).toEqual({ model_type: 'llama' });
  });

  it.skipIf(allowed && !canLink)('asks for nothing that is there already', async () => {
    links = allowed;
    await download(hub());
    const again = await download(hub());
    expect(again.asked.filter(({ url }) => url.includes('/resolve/'))).toEqual([]);
  });
});

describe('a model download', () => {
  it('shows no half of a model while it runs, and keeps the old commit until the end', async () => {
    links = false;
    const { path } = await download(hub());
    const newer = 'b'.repeat(40);
    const plan = await planModelDownload('a/b', hub(newer, new Uint8Array([...WEIGHTS])).client);
    await mkdir(join(path, 'blobs'), { recursive: true });
    await writeFile(plan.files[0]!.target, CONFIG);
    expect(await readFile(join(path, 'refs', 'main'), 'utf8')).toBe(SHA);
    expect(await readdir(join(path, 'snapshots'))).toEqual([SHA]);

    await discardModelDownload('a/b');
    expect(await readdir(join(path, 'blobs')).catch(() => 'gone')).toBe('gone');
    expect(await listCachedModels()).toHaveLength(1);
  });

  it('leaves no trace of a cancelled first download', async () => {
    const plan = await planModelDownload('a/b', hub().client);
    await mkdir(join(plan.folder, 'blobs'), { recursive: true });
    await writeFile(plan.files[1]!.target, 'half');
    await discardModelDownload('a/b');
    expect(await readdir(cache)).toEqual([]);
  });

  it('writes nothing outside the folder of the model', async () => {
    const names = ['pytorch_model\\..\\..\\..\\x.bin', '../x.safetensors', 'C:x.safetensors'];
    const answers = (siblings: unknown[], sha = SHA) =>
      fakeHub({ '/api/models/a/b': { id: 'a/b', sha, siblings } }).client;
    const config = listed('config.json', CONFIG);
    for (const name of names) {
      const files = [config, listed(name, WEIGHTS, true)];
      await expect(planModelDownload('a/b', answers(files)), name).rejects.toThrow('no weights');
    }
    const whole = [config, listed('model.safetensors', WEIGHTS, true)];
    const unnamed = [config, { ...whole[1], blobId: '../../x', lfs: { sha256: '../../x' } }];
    for (const client of [answers(unnamed), answers(whole, '../../x')]) {
      await expect(planModelDownload('a/b', client)).rejects.toThrow('gave no checksums');
    }
  });

  it('refuses a repository without weights TrainLoss can use', async () => {
    const { client } = fakeHub({
      '/api/models/a/b': { id: 'a/b', sha: SHA, siblings: [listed('model-Q4.gguf', WEIGHTS)] },
    });
    await expect(planModelDownload('a/b', client)).rejects.toThrow(
      'a/b has no weights TrainLoss can use',
    );
  });
});
