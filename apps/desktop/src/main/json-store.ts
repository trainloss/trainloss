import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { app } from 'electron';

/**
 * A JSON file in the user data directory. Writes go to a temporary file first and are
 * renamed into place, so a crash never leaves a half-written file behind.
 */
export class JsonStore<T extends object> {
  private readonly path: string;
  private cache: T | null = null;
  private writing: Promise<void> = Promise.resolve();

  constructor(
    name: string,
    private readonly defaults: T,
  ) {
    this.path = join(app.getPath('userData'), `${name}.json`);
  }

  async read(): Promise<T> {
    if (this.cache) return this.cache;
    try {
      const parsed = JSON.parse(await readFile(this.path, 'utf8')) as Partial<T>;
      this.cache = { ...this.defaults, ...parsed };
    } catch {
      this.cache = { ...this.defaults };
    }
    return this.cache;
  }

  async write(value: T): Promise<void> {
    this.cache = value;
    const temporary = `${this.path}.tmp`;
    this.writing = this.writing.then(async () => {
      await mkdir(dirname(this.path), { recursive: true });
      await writeFile(temporary, JSON.stringify(value, null, 2), 'utf8');
      await rename(temporary, this.path);
    });
    return this.writing;
  }

  async update(change: (value: T) => T): Promise<T> {
    const next = change(await this.read());
    await this.write(next);
    return next;
  }
}
