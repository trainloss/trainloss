import {
  mkdir,
  mkdtemp,
  readdir,
  readFile,
  realpath,
  rm,
  symlink,
  writeFile,
} from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import type * as Workspace from './workspace';

const folders = vi.hoisted(() => ({ data: '' }));
const trashed = vi.hoisted(() => [] as string[]);
vi.mock('electron', () => ({
  app: { getPath: () => folders.data },
  BrowserWindow: { getAllWindows: () => [], getFocusedWindow: () => null },
  dialog: {},
  shell: { trashItem: async (path: string) => trashed.push(path), showItemInFolder: vi.fn() },
}));

let base: string;
let root: string;
let workspace: typeof Workspace;
/** Creating links can need extra permissions; the tests about them are skipped then. */
let linked = false;

beforeAll(async () => {
  base = await realpath(await mkdtemp(join(tmpdir(), 'trainloss-workspace-')));
  folders.data = join(base, 'data');
  root = join(base, 'project');
  await mkdir(join(root, 'real'), { recursive: true });
  await writeFile(join(root, 'real', 'kept.txt'), 'kept');
  try {
    await symlink(join(root, 'real'), join(root, 'link'), 'junction');
    linked = true;
  } catch {
    // See `linked`.
  }
  workspace = await import('./workspace');
  await workspace.openFolder(root);
});

afterAll(async () => {
  await workspace.closeWorkspace();
  await rm(base, { recursive: true, force: true });
});

describe('listDirectory', () => {
  it('lists a link to a folder as a folder, with its own path for what is inside', async (context) => {
    if (!linked) context.skip();
    const link = join(root, 'link');
    expect(await workspace.listDirectory(root)).toContainEqual({
      name: 'link',
      path: link,
      kind: 'directory',
      link: true,
    });
    expect(await workspace.listDirectory(link)).toEqual([
      { name: 'kept.txt', path: join(link, 'kept.txt'), kind: 'file' },
    ]);
  });

  it('says that a link leads out of the folder', async (context) => {
    if (!linked) context.skip();
    await mkdir(join(base, 'elsewhere'));
    await symlink(join(base, 'elsewhere'), join(root, 'away'), 'junction');
    await expect(workspace.listDirectory(join(root, 'away'))).rejects.toThrow(
      'away leads outside the open folder through a link',
    );
  });
});

describe('renameEntry', () => {
  it('changes only the capitals of a name', async () => {
    await writeFile(join(root, 'readme.md'), 'text');
    await workspace.renameEntry(join(root, 'readme.md'), join(root, 'README.md'));
    const names = await readdir(root);
    expect(names).toContain('README.md');
    expect(names).not.toContain('readme.md');
    expect(await readFile(join(root, 'README.md'), 'utf8')).toBe('text');
  });

  it('refuses a name another entry has', async () => {
    await writeFile(join(root, 'a.txt'), 'a');
    await writeFile(join(root, 'b.txt'), 'b');
    await expect(workspace.renameEntry(join(root, 'a.txt'), join(root, 'b.txt'))).rejects.toThrow(
      'b.txt already exists',
    );
    expect(await readFile(join(root, 'b.txt'), 'utf8')).toBe('b');
  });

  it('refuses to move an entry out of the folder', async () => {
    await expect(
      workspace.renameEntry(join(root, 'a.txt'), join(root, '..', 'a.txt')),
    ).rejects.toThrow('outside');
  });

  it('renames a link, not what it points to', async (context) => {
    if (!linked) context.skip();
    await workspace.renameEntry(join(root, 'link'), join(root, 'renamed-link'));
    expect(await readdir(root)).toEqual(expect.arrayContaining(['real', 'renamed-link']));
    await workspace.renameEntry(join(root, 'renamed-link'), join(root, 'link'));
  });
});

describe('trashEntry', () => {
  it('deletes a link, not what it points to', async (context) => {
    if (!linked) context.skip();
    await workspace.trashEntry(join(root, 'link'));
    expect(trashed).toEqual([join(root, 'link')]);
  });
});
