import { watch, type FSWatcher } from 'node:fs';
import { dirname, join, sep } from 'node:path';
import { isUnfinishedFile } from '@shared/hub';

const IGNORED_SEGMENTS = new Set(['.git', 'node_modules', '__pycache__', '.venv', '.mypy_cache']);
const DEBOUNCE_MS = 150;

function isIgnored(relativePath: string): boolean {
  // A file that is still arriving changes many times a second, and nothing reads it yet.
  if (isUnfinishedFile(relativePath)) return true;
  return relativePath.split(/[\\/]/).some((segment) => IGNORED_SEGMENTS.has(segment));
}

/**
 * Watches a folder tree with one native recursive watcher and reports, in batches, the
 * directories whose contents changed.
 */
export class TreeWatcher {
  private watcher: FSWatcher | null = null;
  private pending = new Set<string>();
  private timer: NodeJS.Timeout | null = null;

  constructor(
    private readonly root: string,
    private readonly onChange: (directories: string[]) => void,
  ) {}

  start(): void {
    this.watcher = watch(this.root, { recursive: true }, (_event, filename) => {
      if (!filename) {
        this.queue(this.root);
        return;
      }
      const relativePath = filename.toString();
      if (isIgnored(relativePath)) return;
      const changed = join(this.root, relativePath);
      // A change to a file shows up in its parent's listing; a renamed or new folder
      // also changes its own listing.
      this.queue(dirname(changed));
      this.queue(changed);
    });
    this.watcher.on('error', () => this.stop());
  }

  private queue(path: string): void {
    this.pending.add(path.endsWith(sep) ? path.slice(0, -1) : path);
    if (this.timer) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      const paths = [...this.pending];
      this.pending.clear();
      this.onChange(paths);
    }, DEBOUNCE_MS);
  }

  stop(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    this.pending.clear();
    this.watcher?.close();
    this.watcher = null;
  }
}
