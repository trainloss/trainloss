import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { cacheRepoName, findModelFolders, inspectLocal } from './local';

function safetensors(header: object): Buffer {
  const json = Buffer.from(JSON.stringify(header));
  const prefix = Buffer.alloc(8);
  prefix.writeBigUInt64LE(BigInt(json.length));
  return Buffer.concat([prefix, json]);
}

describe('local models', () => {
  let root: string;

  beforeAll(async () => {
    root = await mkdtemp(join(tmpdir(), 'trainloss-models-'));
    const model = join(root, 'checkpoints', 'step-100');
    await mkdir(model, { recursive: true });
    await writeFile(join(model, 'config.json'), JSON.stringify({ model_type: 'gpt2' }));
    await writeFile(
      join(model, 'model.safetensors'),
      safetensors({ 'wte.weight': { dtype: 'F32', shape: [10, 4], data_offsets: [0, 160] } }),
    );
    await writeFile(join(model, 'tokenizer.json'), '{}');

    const repo = join(root, 'models--org--tiny');
    const snapshot = join(repo, 'snapshots', 'abc123');
    await mkdir(snapshot, { recursive: true });
    await mkdir(join(repo, 'refs'));
    await writeFile(join(repo, 'refs', 'main'), 'abc123\n');
    await writeFile(
      join(snapshot, 'model.safetensors'),
      safetensors({ 'lm_head.weight': { dtype: 'BF16', shape: [10, 4], data_offsets: [0, 80] } }),
    );

    await mkdir(join(root, 'node_modules', 'pkg'), { recursive: true });
    await writeFile(join(root, 'node_modules', 'pkg', 'x.safetensors'), '');
  });

  afterAll(() => rm(root, { recursive: true, force: true }));

  it('reads a model folder', async () => {
    const info = await inspectLocal(join(root, 'checkpoints', 'step-100'));
    expect(info.name).toBe('step-100');
    expect(info.config).toEqual({ model_type: 'gpt2' });
    expect(info.hasTokenizer).toBe(true);
    expect(info.tensors).toEqual([
      { name: 'wte.weight', dtype: 'F32', shape: [10, 4], file: 'model.safetensors' },
    ]);
  });

  it('reads a cache snapshot whose files link to blobs', async (context) => {
    const repo = join(root, 'models--org--linked');
    const snapshot = join(repo, 'snapshots', 'def456');
    await mkdir(join(repo, 'blobs'), { recursive: true });
    await mkdir(snapshot, { recursive: true });
    await writeFile(
      join(repo, 'blobs', 'f00d'),
      safetensors({ 'wte.weight': { dtype: 'F16', shape: [10, 4], data_offsets: [0, 80] } }),
    );
    try {
      await symlink(join(repo, 'blobs', 'f00d'), join(snapshot, 'model.safetensors'));
    } catch {
      context.skip('This system cannot create symbolic links');
    }
    const info = await inspectLocal(repo);
    expect(info.tensors).toEqual([
      { name: 'wte.weight', dtype: 'F16', shape: [10, 4], file: 'model.safetensors' },
    ]);
  });

  it('follows the Hugging Face cache layout', async () => {
    const info = await inspectLocal(join(root, 'models--org--tiny'));
    expect(info.name).toBe('org/tiny');
    expect(info.path).toBe(join(root, 'models--org--tiny', 'snapshots', 'abc123'));
    expect(info.tensors[0]?.name).toBe('lm_head.weight');
  });

  it('finds model folders and skips dependencies', async () => {
    const found = await findModelFolders(root);
    expect(found).toContain(join(root, 'checkpoints', 'step-100'));
    expect(found.some((path) => path.includes('node_modules'))).toBe(false);
  });

  it('names cache folders after their repository', () => {
    expect(cacheRepoName('/cache/models--HuggingFaceTB--SmolLM2-135M')).toBe(
      'HuggingFaceTB/SmolLM2-135M',
    );
    expect(cacheRepoName('/work/run')).toBeNull();
  });
});
