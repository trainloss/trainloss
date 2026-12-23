import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { bytes, fakeHub, gitHash, serveFile, sha256, type Answer } from './fake-hub';
import {
  arrivingPath,
  removeEmptyFolders,
  removeUnfinished,
  transfer,
  transferAll,
  waitingPath,
  type RemoteFile,
} from './transfer';

const folder = await mkdtemp(join(tmpdir(), 'trainloss-transfer-'));
afterAll(() => rm(folder, { recursive: true, force: true }));

const CONTENT = bytes('0123456789'.repeat(20));

let files = 0;
/** A file to fetch into a folder of its own, and what has been counted of it. */
async function setup(answer: Answer, changes: Partial<RemoteFile> = {}) {
  const home = join(folder, `file-${(files += 1)}`);
  await mkdir(home);
  const hub = fakeHub({ '/file': answer });
  const file: RemoteFile = {
    name: 'model.safetensors',
    url: '/file',
    size: CONTENT.byteLength,
    checksum: { kind: 'sha256', value: sha256(CONTENT) },
    target: join(home, 'blob'),
    ...changes,
  };
  const stop = new AbortController();
  const counted = { all: 0, fresh: 0 };
  const run = () =>
    transfer(hub.client, file, {
      signal: stop.signal,
      waits: [0, 0],
      onBytes: (change, fresh) => {
        counted.all += change;
        if (fresh) counted.fresh += change;
      },
    });
  return { hub, file, home, stop, counted, run };
}

/** An answer whose connection breaks after some bytes. */
function broken(content: Uint8Array, status = 200) {
  return new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(content);
      },
      pull(controller) {
        controller.error(new Error('net::ERR_CONNECTION_RESET'));
      },
    }),
    { status },
  );
}

describe('transfer', () => {
  it('downloads a file, and leaves one that is there alone', async () => {
    const { run, file, home, hub, counted } = await setup(serveFile(CONTENT));
    await run();
    expect(new Uint8Array(await readFile(file.target))).toEqual(CONTENT);
    expect(await readdir(home)).toEqual(['blob']);
    expect(counted).toEqual({ all: 200, fresh: 200 });
    await run();
    expect(hub.asked).toHaveLength(1);
    expect(counted).toEqual({ all: 400, fresh: 200 });
  });

  it('goes on from what an earlier attempt left', async () => {
    const { run, file, hub, counted } = await setup(serveFile(CONTENT));
    await writeFile(arrivingPath(file.target), CONTENT.slice(0, 150));
    await run();
    expect(hub.asked.map(({ range }) => range)).toEqual(['bytes=150-']);
    expect(new Uint8Array(await readFile(file.target))).toEqual(CONTENT);
    expect(counted).toEqual({ all: 200, fresh: 50 });
  });

  it('starts over when the server cannot send the rest alone', async () => {
    const { run, file, counted } = await setup(() => new Response(CONTENT.slice()));
    await writeFile(arrivingPath(file.target), CONTENT.slice(0, 150));
    await run();
    expect(new Uint8Array(await readFile(file.target))).toEqual(CONTENT);
    expect(counted).toEqual({ all: 200, fresh: 200 });
  });

  it('tries again when the connection drops, from where it stopped', async () => {
    let asked = 0;
    const { run, hub, counted } = await setup(({ range }: { range: number }) => {
      asked += 1;
      if (asked > 4) return serveFile(CONTENT)({ range });
      return broken(CONTENT.slice(range, range + 40), range ? 206 : 200);
    });
    // Each attempt brings bytes, so four drops are not too many for two waits.
    await run();
    expect(hub.asked.map(({ range }) => range)).toEqual([
      null,
      'bytes=40-',
      'bytes=80-',
      'bytes=120-',
      'bytes=160-',
    ]);
    expect(counted).toEqual({ all: 200, fresh: 200 });
  });

  it('gives up when nothing arrives any more, and keeps what did', async () => {
    const { run, file, hub } = await setup(({ range }: { range: number }) => {
      if (range) throw new TypeError('net::ERR_INTERNET_DISCONNECTED');
      return broken(CONTENT.slice(0, 120));
    });
    await expect(run()).rejects.toThrow('Could not reach hub.test. Check the internet connection');
    expect(hub.asked).toHaveLength(3);
    expect((await readFile(arrivingPath(file.target))).byteLength).toBe(120);
  });

  it('does not repeat a request that was refused', async () => {
    const { run, hub } = await setup(
      () => new Response('', { status: 401, headers: { 'X-Error-Code': 'GatedRepo' } }),
    );
    await expect(run()).rejects.toThrow(/gated/);
    expect(hub.asked).toHaveLength(1);
  });

  it('fetches a damaged file once more, then says so', async () => {
    const wrong = bytes('x'.repeat(200));
    let sent = 0;
    const once = await setup(
      () => new Response((sent += 1) === 1 ? wrong.slice() : CONTENT.slice()),
    );
    await once.run();
    expect(new Uint8Array(await readFile(once.file.target))).toEqual(CONTENT);

    const always = await setup(() => new Response(wrong.slice()));
    await expect(always.run()).rejects.toThrow(
      'model.safetensors does not match what the Hugging Face Hub lists',
    );
    expect(await readdir(always.home)).toEqual([]);
    expect(always.counted.all).toBe(0);
  });

  it('checks small files by the hash Git gives them', async () => {
    const good = { kind: 'git', value: gitHash(CONTENT) } as const;
    await (await setup(serveFile(CONTENT), { checksum: good })).run();
    const bad = { kind: 'git', value: gitHash(bytes('other')) } as const;
    await expect((await setup(serveFile(CONTENT), { checksum: bad })).run()).rejects.toThrow(
      /does not match/,
    );
  });

  it('makes an empty file', async () => {
    const { run, file } = await setup(() => new Response(''), { size: 0, checksum: null });
    await run();
    expect((await readFile(file.target)).byteLength).toBe(0);
  });

  it('stops when it is cancelled, without another attempt', async () => {
    const { run, stop, hub, file } = await setup(() => {
      stop.abort(new Error('cancelled'));
      return broken(CONTENT.slice(0, 10));
    });
    await expect(run()).rejects.toThrow('cancelled');
    expect(hub.asked).toHaveLength(1);
    await expect(readFile(file.target)).rejects.toThrow();
  });

  it('counts a silent connection as lost', async () => {
    const { file, stop } = await setup(null);
    let asked = 0;
    const hub = fakeHub({
      '/file': ({ range }: { range: number }) => {
        asked += 1;
        if (asked > 1) return serveFile(CONTENT)({ range });
        return new Response(new ReadableStream({ start: (c) => c.enqueue(CONTENT.slice(0, 50)) }));
      },
    });
    const silent = transfer(hub.client, file, {
      signal: stop.signal,
      waits: [0],
      stallMs: 20,
      onBytes: () => undefined,
    });
    // The stand-in stream does not end with its request, as a real one does.
    await expect(
      Promise.race([silent, new Promise((done) => setTimeout(done, 60))]),
    ).resolves.toBeUndefined();
  });
});

describe('transferAll', () => {
  it('stops the other files when one fails', async () => {
    const hub = fakeHub({ '/good': serveFile(CONTENT) });
    const home = join(folder, 'several');
    const file = (name: string, url: string): RemoteFile => ({
      name,
      url,
      size: CONTENT.byteLength,
      checksum: null,
      target: join(home, name),
    });
    const options = { signal: new AbortController().signal, onBytes: () => undefined, waits: [] };
    await transferAll(hub.client, [file('a', '/good'), file('b', '/good')], options);
    expect((await readdir(home)).sort()).toEqual(['a', 'b']);
    await expect(
      transferAll(hub.client, [file('c', '/missing'), file('d', '/good')], options, 1),
    ).rejects.toThrow('Not found on the Hugging Face Hub');
    expect((await readdir(home)).sort()).toEqual(['a', 'b']);
  });
});

describe('leftovers of a cancelled download', () => {
  it('removes only its own files, and only folders it made', async () => {
    const made = join(folder, 'project', 'data');
    const home = join(made, 'stories', 'en');
    await mkdir(home, { recursive: true });
    const target = join(home, 'train.parquet');
    await writeFile(waitingPath(target), 'whole');
    await writeFile(arrivingPath(target), 'half');
    await writeFile(join(made, 'notes.txt'), 'mine');
    await removeUnfinished(home);
    await removeEmptyFolders(home, made);
    expect(await readdir(made)).toEqual(['notes.txt']);

    await writeFile(join(made, 'other.trainloss'), 'x');
    await removeUnfinished(join(folder, 'not there'));
    await removeEmptyFolders(join(folder, 'project'), made);
    expect(await readdir(join(folder, 'project'))).toEqual(['data']);
  });
});
