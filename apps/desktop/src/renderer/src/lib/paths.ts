/** Path helpers that work on both Windows and POSIX paths without Node. */

export function separatorOf(path: string): string {
  return path.includes('\\') && !path.includes('/') ? '\\' : '/';
}

export function basename(path: string): string {
  const trimmed = path.replace(/[\\/]+$/, '');
  const index = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'));
  return index === -1 ? trimmed : trimmed.slice(index + 1);
}

export function dirname(path: string): string {
  const trimmed = path.replace(/[\\/]+$/, '');
  const index = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\'));
  return index <= 0 ? trimmed : trimmed.slice(0, index);
}

export function joinPath(dir: string, name: string): string {
  const sep = separatorOf(dir);
  return dir.endsWith(sep) ? `${dir}${name}` : `${dir}${sep}${name}`;
}

export function extension(path: string): string {
  const name = basename(path);
  const index = name.lastIndexOf('.');
  return index <= 0 ? '' : name.slice(index + 1).toLowerCase();
}

/** Whether `path` is `dir` itself or something inside it. */
export function isWithin(dir: string, path: string): boolean {
  if (path === dir) return true;
  const folder = dir.replace(/[\\/]+$/, '');
  return path.startsWith(folder) && /[\\/]/.test(path.charAt(folder.length));
}

/** Where `path` is once `from`, a file or a folder, is renamed to `to`. */
export function movedPath(path: string, from: string, to: string): string {
  return isWithin(from, path) ? to + path.slice(from.length) : path;
}

export function relativeTo(root: string, path: string): string {
  if (!isWithin(root, path)) return path;
  return path.slice(root.length).replace(/^[\\/]/, '');
}

/** Rejects names that would create a path instead of a single entry. */
export function isValidName(name: string): boolean {
  return name.trim().length > 0 && !/[\\/]/.test(name) && name !== '.' && name !== '..';
}
