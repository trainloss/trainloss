import type { GitDiffFile } from '@shared/git';
import { openChange } from './actions';
import { splitPath } from './diff';
import styles from './Git.module.css';
import { RowDir } from './RowDir';

interface FolderBodyProps {
  root: string;
  /** The folder in the repository, with the slash git ends it in. */
  path: string;
  folder: NonNullable<GitDiffFile['folder']>;
}

/** The files of a folder git does not know yet. Each opens on its own page. */
export function FolderBody({ root, path, folder }: FolderBodyProps) {
  if (folder.files[0] === path) {
    return (
      <p className={styles.diffNote}>
        This folder is a Git repository of its own. Staging it records the commit it is on, not its
        files.
      </p>
    );
  }
  const left = folder.total - folder.files.length;
  return (
    <>
      <ul className={styles.folderFiles} aria-label={`Files in ${path}`}>
        {folder.files.map((file) => {
          const { name, dir } = splitPath(file.slice(path.length));
          return (
            <li key={file} className={styles.row}>
              <button
                type="button"
                className={styles.rowMain}
                onClick={() => openChange(root, { path: file, code: '?' }, false)}
              >
                <span className={styles.rowName}>{name}</span>
                {dir ? <RowDir dir={dir} /> : null}
              </button>
            </li>
          );
        })}
      </ul>
      {left > 0 ? (
        <p className={styles.diffNote}>
          {left.toLocaleString()} more {left === 1 ? 'file is' : 'files are'} not listed.
        </p>
      ) : null}
    </>
  );
}
