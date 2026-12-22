import { basename } from 'node:path';

/** What went wrong with a file, by the system's error code. */
const WORDS: Record<string, (name: string) => string> = {
  EEXIST: (name) => `${name} already exists`,
  ENOENT: (name) => `${name} was not found`,
  EISDIR: (name) => `${name} is a folder`,
  ENOTDIR: (name) => `Part of the path to ${name} is a file, not a folder`,
  ENOTEMPTY: (name) => `${name} is not empty`,
  EBUSY: (name) => `${name} is in use, by a terminal, a notebook or another program`,
  EACCES: (name) => `${name} is in use, or you do not have permission to change it`,
  EPERM: (name) => `${name} is in use, or you do not have permission to change it`,
  EROFS: (name) => `${name} is on a disk that cannot be written to`,
  ENOSPC: () => 'The disk is full',
  ENAMETOOLONG: () => 'That name is too long',
  EINVAL: (name) => `${name} is not a name a file can have here`,
};

/**
 * Runs a file operation the user asked for. A system error comes out in words, in place of
 * its code and the full path.
 */
export async function inWords<T>(path: string, work: () => Promise<T>): Promise<T> {
  try {
    return await work();
  } catch (error) {
    const words = WORDS[(error as NodeJS.ErrnoException).code ?? ''];
    throw words ? new Error(words(basename(path)), { cause: error }) : error;
  }
}
