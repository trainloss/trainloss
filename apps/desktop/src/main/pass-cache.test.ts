import { mkdir, mkdtemp, readdir, rm, utimes, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it, vi } from 'vitest';

const folders = vi.hoisted(() => ({ data: '' }));
vi.mock('electron', () => ({ app: { getPath: () => folders.data } }));

const { getCachedPass, putCachedPass, trimPassCache } = await import('./pass-cache');

folders.data = await mkdtemp(join(tmpdir(), 'trainloss-pass-cache-'));
afterAll(() => rm(folders.data, { recursive: true, force: true }));

const hub = (text: string) => ({
  key: JSON.stringify({ source: { kind: 'hub', repo: 'org/model', revision: 'abc' }, text }),
  files: null,
});

describe('the pass store', () => {
  it('gives back what it stored, and nothing for a pass never run', async () => {
    await putCachedPass(hub('The capital of France is'), '{"id":7}');
    expect(await getCachedPass(hub('The capital of France is'))).toBe('{"id":7}');
    expect(await getCachedPass(hub('Once upon a time'))).toBeNull();
  });

  it('sets a pass aside when a local model’s files change', async () => {
    const model = join(folders.data, 'model');
    await mkdir(model, { recursive: true });
    const weights = join(model, 'model.safetensors');
    await writeFile(weights, 'weights');
    const key = { key: 'local model, the cat', files: model };
    await putCachedPass(key, '{"id":1}');
    expect(await getCachedPass(key)).toBe('{"id":1}');
    // Trained again in place: the same size, a new modification time.
    const later = new Date(Date.now() + 60_000);
    await utimes(weights, later, later);
    expect(await getCachedPass(key)).toBeNull();
  });

  it('refuses keys and values that are not strings', async () => {
    await expect(putCachedPass({ key: 3, files: null }, '{}')).rejects.toThrow();
    await expect(putCachedPass(hub('x'), { id: 1 })).rejects.toThrow();
  });

  it('trims the least recently used passes first', async () => {
    const store = join(folders.data, 'pass-cache');
    await rm(store, { recursive: true, force: true });
    const value = 'x'.repeat(1000);
    for (const [text, minutes] of [
      ['old', 3],
      ['middle', 2],
      ['new', 1],
    ] as const) {
      const before = new Set(await readdir(store).catch(() => [] as string[]));
      await putCachedPass(hub(text), value);
      const added = (await readdir(store)).find((name) => !before.has(name));
      const used = new Date(Date.now() - minutes * 60_000);
      if (added) await utimes(join(store, added), used, used);
    }
    await trimPassCache(2500);
    expect(await getCachedPass(hub('old'))).toBeNull();
    expect(await getCachedPass(hub('middle'))).toBe(value);
    expect(await getCachedPass(hub('new'))).toBe(value);
  });
});
