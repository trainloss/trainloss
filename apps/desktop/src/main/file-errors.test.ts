import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { inWords } from './file-errors';

let folder: string;

beforeAll(async () => {
  folder = await mkdtemp(join(tmpdir(), 'trainloss-errors-'));
});

afterAll(() => rm(folder, { recursive: true, force: true }));

describe('inWords', () => {
  it('says what a system error means', async () => {
    const missing = join(folder, 'gone.txt');
    await expect(inWords(missing, () => readFile(missing))).rejects.toThrow(
      /^gone\.txt was not found$/,
    );
    const taken = join(folder, 'taken.txt');
    await writeFile(taken, '');
    await expect(inWords(taken, () => writeFile(taken, '', { flag: 'wx' }))).rejects.toThrow(
      /^taken\.txt already exists$/,
    );
  });

  it('leaves other errors and results alone', async () => {
    await expect(
      inWords('/a', async () => {
        throw new Error('File is binary');
      }),
    ).rejects.toThrow('File is binary');
    await expect(inWords('/a', async () => 7)).resolves.toBe(7);
  });
});
