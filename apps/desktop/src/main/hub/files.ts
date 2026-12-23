import type { ModelFile } from '@shared/models';

/** A file of a repository, with the hash the Hub stores it under. */
export interface HubFile extends ModelFile {
  /** SHA-256 for large files; Git's own hash of the content for the others. Empty without one. */
  etag: string;
  /** Whether `etag` is a SHA-256. */
  large: boolean;
}

interface RawFile {
  rfilename?: unknown;
  size?: unknown;
  blobId?: unknown;
  lfs?: { sha256?: unknown } | null;
}

/** A Git or SHA-256 hash, which a commit or a file can be named after on the disk. */
export const isHash = (value: unknown): value is string =>
  typeof value === 'string' && /^[0-9a-f]{40}(?:[0-9a-f]{24})?$/.test(value);

/**
 * Whether a file stays inside the folder its repository goes to. Names come from whoever
 * made the repository, and Windows takes a backslash in one for a folder.
 */
function staysInside(name: string): boolean {
  return name
    .split('/')
    .every((part) => part && part !== '.' && part !== '..' && !/[\\:\p{Cc}]/u.test(part));
}

/** The files a repository's details list. */
export function parseFiles(siblings: unknown): HubFile[] {
  if (!Array.isArray(siblings)) return [];
  return (siblings as RawFile[]).flatMap((file) => {
    if (typeof file.rfilename !== 'string' || !staysInside(file.rfilename)) return [];
    const sha256 = file.lfs?.sha256;
    return [
      {
        name: file.rfilename,
        size: typeof file.size === 'number' ? file.size : 0,
        etag: [sha256, file.blobId].find(isHash) ?? '',
        large: isHash(sha256),
      },
    ];
  });
}
