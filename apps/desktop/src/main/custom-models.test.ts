import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it, vi } from 'vitest';
import { checkCustomModel, NETWORK_LANDMARKS, type CustomModel } from '@trainloss/models';

vi.mock('electron', () => ({ app: { getPath: () => tmpdir() }, net: { fetch: vi.fn() } }));
vi.mock('./broadcast', () => ({ broadcast: vi.fn() }));

const { CustomModelStore } = await import('./custom-models');

const folder = await mkdtemp(join(tmpdir(), 'trainloss-models-'));
afterAll(() => rm(folder, { recursive: true, force: true }));

const lenet = NETWORK_LANDMARKS[0]!;

function entry(id: string, name: string, released: number): CustomModel {
  const checked = checkCustomModel({
    id,
    name,
    organization: 'Lab',
    released,
    summary: 'A small network.',
    trainingData: 'Digits',
    trainingTokens: null,
    license: null,
    repository: null,
    architecture: {
      kind: 'network',
      input: lenet.input,
      output: lenet.output,
      network: lenet.network,
    },
    papers: { introduced: ['lecun-1998'], foundations: [] },
  });
  if (!checked.ok) throw new Error(checked.problems.join('\n'));
  return checked.model;
}

describe('the model entry store', () => {
  it('lists nothing before the first entry is saved', async () => {
    expect(await new CustomModelStore(join(folder, 'none')).list()).toEqual([]);
  });

  it('saves, lists by release year, replaces and removes entries', async () => {
    const store = new CustomModelStore(join(folder, 'models'));
    expect(await store.save(entry('later', 'Later', 2024))).toBe(false);
    expect(await store.save(entry('earlier', 'Earlier', 2020))).toBe(false);
    expect((await store.list()).map((model) => model.id)).toEqual(['earlier', 'later']);

    expect(await store.save(entry('later', 'Later, again', 2024))).toBe(true);
    expect((await store.get('later'))?.name).toBe('Later, again');

    expect(await store.remove('later')).toBe(true);
    expect(await store.remove('later')).toBe(false);
    expect((await store.list()).map((model) => model.id)).toEqual(['earlier']);
  });

  it('leaves out files that do not parse or no longer pass the check, and odd ids', async () => {
    const where = join(folder, 'broken');
    await mkdir(where, { recursive: true });
    const store = new CustomModelStore(where);
    await store.save(entry('good', 'Good', 2021));
    await writeFile(join(where, 'torn.json'), '{"id": "torn",');
    await writeFile(join(where, 'wrong.json'), JSON.stringify({ id: 'wrong', name: 'Wrong' }));
    expect((await store.list()).map((model) => model.id)).toEqual(['good']);
    expect(await store.get('../good')).toBeNull();
  });
});
