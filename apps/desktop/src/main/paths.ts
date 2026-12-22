import { realpath } from 'node:fs/promises';
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path';

export function isInside(root: string, target: string): boolean {
  const rel = relative(root, target);
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel));
}

/**
 * `root` must already be a real path (see `fs.realpath`).
 *
 * Resolves `target` and checks that it stays inside `root` after following symbolic
 * links. Paths that do not exist yet are checked through their nearest existing parent.
 */
export async function resolveInside(root: string, target: string): Promise<string> {
  const absolute = resolve(target);
  if (!isInside(root, absolute)) {
    throw new Error(`${basename(absolute)} is outside the open folder`);
  }

  let existing = absolute;
  const missing: string[] = [];
  for (;;) {
    try {
      const real = await realpath(existing);
      const full = missing.length > 0 ? join(real, ...missing.reverse()) : real;
      if (!isInside(root, full)) {
        throw new Error(`${basename(absolute)} leads outside the open folder through a link`);
      }
      return full;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      const parent = dirname(existing);
      if (parent === existing) throw error;
      missing.push(basename(existing));
      existing = parent;
    }
  }
}
