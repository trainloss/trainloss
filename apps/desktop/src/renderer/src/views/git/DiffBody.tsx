import { memo, useMemo } from 'react';
import type { GitDiffFile } from '@shared/git';
import { diffRows } from './diff';
import styles from './Git.module.css';

const SIGNS = { add: '+', del: '-', context: ' ', hunk: '', note: '' } as const;

/** A file's patch with old and new line numbers, added and removed lines tinted. */
export const DiffBody = memo(function DiffBody({ file }: { file: GitDiffFile }) {
  const rows = useMemo(() => diffRows(file.patch), [file.patch]);
  if (file.binary)
    return <p className={styles.diffNote}>Binary file. Its contents are not shown.</p>;
  if (!rows.length) {
    return (
      <p className={styles.diffNote}>
        {file.code === 'R' ? 'Renamed without changes.' : 'No changes to show.'}
      </p>
    );
  }
  return (
    <div className={styles.diff} role="table" aria-label={`Changes in ${file.path}`}>
      {rows.map((row, index) =>
        row.kind === 'hunk' ? (
          <div key={index} className={styles.hunk} role="row">
            <span className={styles.hunkMark} aria-hidden>
              ⋯
            </span>
            <span className={styles.hunkText}>{row.text}</span>
          </div>
        ) : (
          <div key={index} className={styles.line} data-kind={row.kind} role="row">
            <span className={styles.number} aria-label="Old line">
              {row.old ?? ''}
            </span>
            <span className={styles.number} aria-label="New line">
              {row.new ?? ''}
            </span>
            <span className={styles.sign} aria-hidden>
              {SIGNS[row.kind]}
            </span>
            <span className={styles.lineText}>{row.text || ' '}</span>
          </div>
        ),
      )}
      {file.cut ? (
        <p className={styles.diffNote}>The rest of this file’s changes are too long to show.</p>
      ) : null}
    </div>
  );
});
