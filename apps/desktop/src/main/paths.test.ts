import { mkdtemp, mkdir, realpath, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { isInside, resolveInside } from './paths';

describe('isInside', () => {
  it('accepts the root and its children', () => {
    expect(isInside('/work', '/work')).toBe(true);
    expect(isInside('/work', '/work/a/b')).toBe(true);
  });

  it('rejects siblings and parents', () => {
    expect(isInside('/work', '/workspace')).toBe(false);
    expect(isInside('/work', '/')).toBe(false);
    expect(isInside('/work', '/work/../etc')).toBe(false);
  });
});

describe('resolveInside', () => {
  let root: string;
  let outside: string;
  let linked = false;

  beforeAll(async () => {
    const base = await realpath(await mkdtemp(join(tmpdir(), 'trainloss-paths-')));
    root = join(base, 'root');
    outside = join(base, 'outside');
    await mkdir(join(root, 'src'), { recursive: true });
    await mkdir(outside);
    await writeFile(join(root, 'src', 'a.py'), '');
    try {
      await symlink(outside, join(root, 'escape'), 'junction');
      linked = true;
    } catch {
      // Creating links can need extra permissions; the link test is skipped then.
    }
  });

  afterAll(async () => {
    await rm(join(root, '..'), { recursive: true, force: true });
  });

  it('resolves existing files', async () => {
    await expect(resolveInside(root, join(root, 'src', 'a.py'))).resolves.toContain('a.py');
  });

  it('resolves files that do not exist yet', async () => {
    await expect(resolveInside(root, join(root, 'src', 'new', 'b.py'))).resolves.toContain('b.py');
  });

  it('rejects traversal', async () => {
    await expect(resolveInside(root, join(root, '..', 'outside'))).rejects.toThrow();
  });

  it('rejects links that leave the root', async (context) => {
    if (!linked) context.skip();
    await expect(resolveInside(root, join(root, 'escape'))).rejects.toThrow();
    await expect(resolveInside(root, join(root, 'escape', 'file.txt'))).rejects.toThrow();
  });
});
