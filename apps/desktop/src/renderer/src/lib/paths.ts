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

export function relativeTo(root: string, path: string): string {
  if (!path.startsWith(root)) return path;
  return path.slice(root.length).replace(/^[\\/]/, '');
}

/** Rejects names that would create a path instead of a single entry. */
export function isValidName(name: string): boolean {
  return name.trim().length > 0 && !/[\\/]/.test(name) && name !== '.' && name !== '..';
}
