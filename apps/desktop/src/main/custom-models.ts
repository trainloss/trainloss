import { mkdir, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { app } from 'electron';
import { checkCustomModel, type CustomModel, type Paper } from '@trainloss/models';
import { broadcast } from './broadcast';
import { papers, setCustomPaperLookup } from './papers';

/**
 * Model entries made from papers, one JSON file each in the app's data folder, so they
 * stay listed in every project. Each file is checked again when it is read, and one that
 * no longer passes is left out rather than shown half-working.
 */
export class CustomModelStore {
  constructor(private readonly folder: string) {}

  private file(id: string): string {
    return join(this.folder, `${id}.json`);
  }

  async list(): Promise<CustomModel[]> {
    let names: string[];
    try {
      names = await readdir(this.folder);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return [];
      throw error;
    }
    const models: CustomModel[] = [];
    for (const name of names.filter((entry) => entry.endsWith('.json'))) {
      const model = await this.read(join(this.folder, name));
      if (model) models.push(model);
    }
    return models.sort((a, b) => a.released - b.released || a.name.localeCompare(b.name));
  }

  async get(id: string): Promise<CustomModel | null> {
    if (!/^[a-z0-9][a-z0-9-]{1,63}$/.test(id)) return null;
    return this.read(this.file(id));
  }

  private async read(file: string): Promise<CustomModel | null> {
    let raw: unknown;
    try {
      raw = JSON.parse(await readFile(file, 'utf8'));
    } catch {
      return null;
    }
    const checked = checkCustomModel(raw);
    return checked.ok ? checked.model : null;
  }

  /** Saves a checked entry. Returns true when it replaced one with the same id. */
  async save(model: CustomModel): Promise<boolean> {
    const replaced = (await this.get(model.id)) !== null;
    await mkdir(this.folder, { recursive: true });
    const file = this.file(model.id);
    const partial = `${file}.${process.pid}.${Date.now()}.part`;
    await writeFile(partial, `${JSON.stringify(model, null, 2)}\n`, 'utf8');
    await rename(partial, file);
    return replaced;
  }

  async remove(id: string): Promise<boolean> {
    if (!(await this.get(id))) return false;
    await rm(this.file(id), { force: true });
    return true;
  }
}

let store: CustomModelStore | null = null;

export function customModels(): CustomModelStore {
  store ??= new CustomModelStore(join(app.getPath('userData'), 'models'));
  return store;
}

// A model entry's papers open from the entry.
setCustomPaperLookup(async (model, id): Promise<Paper | null> => {
  const entry = await customModels().get(model);
  if (!entry) return null;
  return (
    [...entry.papers.introduced, ...entry.papers.foundations].find((paper) => paper.id === id) ??
    null
  );
});

/** Tells the window the list changed. */
export async function announceCustomModels(): Promise<void> {
  broadcast('models:customChanged', await customModels().list());
}

/** Removes an entry and the paper copies kept for it. */
export async function deleteCustomModel(id: string): Promise<boolean> {
  const removed = await customModels().remove(id);
  if (removed) {
    await papers().forget(id);
    await announceCustomModels();
  }
  return removed;
}
