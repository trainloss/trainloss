import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeEach, describe, expect, it, vi } from 'vitest';

const electron = vi.hoisted(() => ({ data: '', trashItem: vi.fn() }));
vi.mock('electron', () => ({
  app: { getPath: () => electron.data },
  BrowserWindow: { getAllWindows: () => [], getFocusedWindow: () => null },
  dialog: {},
  net: {},
  safeStorage: {},
  shell: { trashItem: electron.trashItem },
}));

const root = await mkdtemp(join(tmpdir(), 'trainloss-remove-'));
afterAll(() => rm(root, { recursive: true, force: true }));
electron.data = join(root, 'app');
process.env['HF_HUB_CACHE'] = join(root, 'hub');

const { downloadedDatasets, recordDownload } = await import('../datasets');
const { removeDownload } = await import('./service');

beforeEach(() => {
  electron.trashItem.mockReset().mockResolvedValue(undefined);
});

describe('removeDownload', () => {
  it('moves a model’s own folder in the cache to the trash', async () => {
    const folder = join(root, 'hub', 'models--owner--name');
    await mkdir(folder, { recursive: true });
    await removeDownload('model', 'owner/name');
    expect(electron.trashItem.mock.calls).toEqual([[folder]]);
  });

  it('touches nothing for a model that is not here, or a name that is not one', async () => {
    await expect(removeDownload('model', 'owner/other')).rejects.toThrow('was not found');
    for (const id of ['..', '../..', 'a/../b', '', null]) {
      await expect(removeDownload('model', id), String(id)).rejects.toThrow();
    }
    expect(electron.trashItem).not.toHaveBeenCalled();
  });

  it('removes only datasets TrainLoss downloaded, and forgets them', async () => {
    const path = join(root, 'project', 'data', 'Stories');
    await mkdir(path, { recursive: true });
    await writeFile(join(path, 'train.jsonl'), '{"text":"Once"}\n');
    await recordDownload({ repository: 'owner/Stories', subset: 'default', path }, [
      { name: 'train', files: 1, of: 1 },
    ]);
    for (const other of [join(root, 'project', 'data'), join(root, 'project'), 'owner/Stories']) {
      await expect(removeDownload('dataset', other)).rejects.toThrow('did not download this');
    }
    expect(electron.trashItem).not.toHaveBeenCalled();
    await removeDownload('dataset', path);
    expect(electron.trashItem.mock.calls).toEqual([[path]]);
    expect(await downloadedDatasets()).toEqual([]);
  });

  it('keeps a dataset it could not move', async () => {
    const path = join(root, 'project', 'data', 'Busy');
    await mkdir(path, { recursive: true });
    await writeFile(join(path, 'train.jsonl'), '{"text":"Once"}\n');
    await recordDownload({ repository: 'owner/Busy', subset: 'default', path }, [
      { name: 'train', files: 1, of: 1 },
    ]);
    electron.trashItem.mockRejectedValue(new Error('0x80270000'));
    await expect(removeDownload('dataset', path)).rejects.toThrow(
      'Busy could not be moved. Another program may be using it',
    );
    expect((await downloadedDatasets()).map((dataset) => dataset.path)).toEqual([path]);
  });
});
