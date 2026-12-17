import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { headerLength, readLocalHeader } from './safetensors';

function file(header: object, data = Buffer.alloc(0)): Buffer {
  const json = Buffer.from(JSON.stringify(header));
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(json.length));
  return Buffer.concat([prefix, json, data]);
}

describe('safetensors headers', () => {
  const dirs: string[] = [];
  afterAll(() => Promise.all(dirs.map((dir) => rm(dir, { recursive: true, force: true }))));

  it('reads tensors and metadata', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'trainloss-'));
    dirs.push(dir);
    const path = join(dir, 'model.safetensors');
    await writeFile(
      path,
      file(
        {
          __metadata__: { format: 'pt' },
          'wte.weight': { dtype: 'F16', shape: [4, 2], data_offsets: [0, 16] },
        },
        Buffer.alloc(16),
      ),
    );
    const header = await readLocalHeader(path);
    expect(header.metadata).toEqual({ format: 'pt' });
    expect(header.tensors).toEqual([
      { name: 'wte.weight', dtype: 'F16', shape: [4, 2], offsets: [0, 16] },
    ]);
  });

  it('rejects other files', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'trainloss-'));
    dirs.push(dir);
    const path = join(dir, 'notes.safetensors');
    await writeFile(path, 'plain text, not a model');
    await expect(readLocalHeader(path)).rejects.toThrow();
    expect(() => headerLength(new Uint8Array(4))).toThrow('Not a safetensors file');
  });

  it('rejects unknown data types', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'trainloss-'));
    dirs.push(dir);
    const path = join(dir, 'bad.safetensors');
    await writeFile(path, file({ x: { dtype: 'Q4', shape: [1], data_offsets: [0, 1] } }));
    await expect(readLocalHeader(path)).rejects.toThrow('Invalid entry for tensor x');
  });
});
