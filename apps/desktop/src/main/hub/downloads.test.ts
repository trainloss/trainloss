import { mkdtemp, readdir, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import type { Download } from '@shared/hub';
import { Downloads, type DownloadKey, type DownloadRequest } from './downloads';
import { bytes, fakeHub, serveFile, sha256, type Answer } from './fake-hub';
import { removeUnfinished, waitingPath } from './transfer';

const folder = await mkdtemp(join(tmpdir(), 'trainloss-downloads-'));
afterAll(() => rm(folder, { recursive: true, force: true }));

const CONTENT = bytes('weights '.repeat(64));
let homes = 0;

function setup(answers: Record<string, Answer>, saved: DownloadKey[] = []) {
  const home = join(folder, `case-${(homes += 1)}`);
  const hub = fakeHub(answers);
  const discarded: DownloadRequest[] = [];
  const states: string[] = [];
  let kept = saved;
  const downloads = new Downloads({
    client: hub.client,
    plan: async (request) => {
      const { repository } = request;
      if (repository === 'no/plan') throw new Error('Nothing to download');
      return {
        folder: home,
        files: [
          {
            name: 'model.safetensors',
            url: `/${repository}`,
            size: CONTENT.byteLength,
            checksum: { kind: 'sha256', value: sha256(CONTENT) },
            target: join(home, repository.replace('/', '-')),
          },
        ],
        finish: async () => home,
      };
    },
    discard: async (request) => {
      discarded.push(request);
      await removeUnfinished(home);
    },
    load: async () => kept,
    save: async (unfinished) => {
      kept = unfinished;
    },
    onChange: (list) => states.push(list.map(({ state }) => state).join(' ')),
  });
  const key = (repository: string): DownloadKey => ({
    id: `model:${repository}`,
    title: repository,
    request: { kind: 'model', repository },
  });
  const settled = (repository: string) => downloads.wait(`model:${repository}`, 5000);
  return { downloads, home, hub, discarded, states, key, settled, unfinished: () => kept };
}

/** An answer that starts only when it is let go. */
function held(content: Uint8Array) {
  let release = () => {};
  const waiting = new Promise<void>((resolve) => (release = resolve));
  return {
    release,
    answer: async (request: { range: number }) => {
      await waiting;
      return serveFile(content)(request);
    },
  };
}

const facts = (download: Download | null) =>
  download && { state: download.state, received: download.received, error: download.error };

describe('Downloads', () => {
  it('runs a download to its end and keeps it listed, but not for the next start', async () => {
    const { downloads, key, settled, home, unfinished, states } = setup({
      '/a/b': serveFile(CONTENT),
    });
    expect(downloads.start(key('a/b')).state).not.toBe('done');
    expect(unfinished()).toHaveLength(1);
    const done = await settled('a/b');
    expect(done).toMatchObject({ state: 'done', path: home, received: 512, bytes: 512, rate: 0 });
    expect(new Uint8Array(await readFile(join(home, 'a-b')))).toEqual(CONTENT);
    expect(unfinished()).toEqual([]);
    expect(states.at(-1)).toBe('done');
    downloads.cancel('model:a/b');
    expect(downloads.list()).toEqual([]);
    expect(await readdir(home)).toEqual(['a-b']);
  });

  it('runs two at a time, in the order they were asked for', async () => {
    const first = held(CONTENT);
    const { downloads, key, settled } = setup({
      '/a/1': first.answer,
      '/a/2': first.answer,
      '/a/3': serveFile(CONTENT),
    });
    for (const name of ['a/1', 'a/2', 'a/3']) downloads.start(key(name));
    expect(downloads.list().map(({ state }) => state)).toEqual(['running', 'running', 'waiting']);
    // Asking again for one that runs changes nothing.
    expect(downloads.start(key('a/1')).state).toBe('running');
    expect(downloads.list()).toHaveLength(3);
    first.release();
    expect((await settled('a/3'))?.state).toBe('done');
  });

  it('keeps a failed download with its reason, and goes on when asked to', async () => {
    const { downloads, key, settled, hub, unfinished } = setup({
      '/a/b': () => new Response('', { status: 403, headers: { 'X-Error-Code': 'GatedRepo' } }),
    });
    downloads.start(key('a/b'));
    expect(facts(await settled('a/b'))).toMatchObject({
      state: 'failed',
      error: expect.stringMatching(/gated/),
    });
    expect(unfinished()).toHaveLength(1);
    hub.answer('/a/b', serveFile(CONTENT));
    downloads.retry('model:a/b');
    expect(facts(await settled('a/b'))).toEqual({ state: 'done', received: 512, error: null });
  });

  it('says why a download could not even be worked out', async () => {
    const { downloads, key, settled } = setup({});
    downloads.start(key('no/plan'));
    expect((await settled('no/plan'))?.error).toBe('Nothing to download');
  });

  it('leaves nothing of a cancelled download, and can start it again at once', async () => {
    const slow = held(CONTENT);
    const { downloads, key, settled, home, discarded, hub, unfinished } = setup({
      '/a/b': slow.answer,
    });
    downloads.start(key('a/b'));
    downloads.cancel('model:a/b');
    expect(downloads.list()).toEqual([]);
    expect(unfinished()).toEqual([]);
    hub.answer('/a/b', serveFile(CONTENT));
    downloads.start(key('a/b'));
    slow.release();
    expect((await settled('a/b'))?.state).toBe('done');
    expect(discarded).toHaveLength(1);
    expect(await readdir(home)).toEqual(['a-b']);
  });

  it('lists what was cut short when the app closed, and can drop or finish it', async () => {
    const saved = ['a/b', 'c/d'].map((repository) => ({
      id: `model:${repository}`,
      title: repository,
      request: { kind: 'model', repository } as const,
    }));
    const { downloads, settled, discarded, unfinished } = setup(
      { '/a/b': serveFile(CONTENT) },
      saved,
    );
    await downloads.restore();
    expect(downloads.list().map(({ state, error }) => [state, error])).toEqual([
      ['failed', 'Stopped when TrainLoss closed'],
      ['failed', 'Stopped when TrainLoss closed'],
    ]);
    downloads.cancel('model:c/d');
    downloads.retry('model:a/b');
    expect((await settled('a/b'))?.state).toBe('done');
    expect(discarded).toEqual([{ kind: 'model', repository: 'c/d' }]);
    expect(unfinished()).toEqual([]);
  });

  it('stops waiting when the time is up or nobody waits any more', async () => {
    const slow = held(CONTENT);
    const { downloads, key } = setup({ '/a/b': slow.answer });
    downloads.start(key('a/b'));
    expect((await downloads.wait('model:a/b', 5))?.state).toBe('running');
    const stop = new AbortController();
    const waiting = downloads.wait('model:a/b', 60_000, stop.signal);
    stop.abort();
    expect((await waiting)?.state).toBe('running');
    expect(await downloads.wait('model:not/there', 60_000)).toBeNull();
    slow.release();
    await downloads.wait('model:a/b', 5000);
  });

  it('refuses a download the disk has no room for', async () => {
    const { client } = fakeHub({});
    const downloads = new Downloads({
      client,
      plan: async () => ({
        folder,
        files: [
          {
            name: 'huge',
            url: '/huge',
            size: 1e18,
            checksum: null,
            target: waitingPath(join(folder, 'huge')),
          },
        ],
        finish: async () => folder,
      }),
      discard: async () => undefined,
      load: async () => [],
      save: async () => undefined,
      onChange: () => undefined,
    });
    downloads.start({ id: 'x', title: 'x', request: { kind: 'model', repository: 'a/b' } });
    expect((await downloads.wait('x', 5000))?.error).toMatch(
      /^This needs .* of space, and the disk has .* free$/,
    );
  });
});
