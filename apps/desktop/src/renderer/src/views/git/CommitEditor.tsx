import { ChevronRight, Copy } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { changeWord, type GitCommitDetail } from '@shared/git';
import { errorMessage, invoke } from '../../lib/bridge';
import { notifyError } from '../../state/notifications';
import { useTabScroll, useTabState } from '../../state/tab-memory';
import { IconButton } from '../../ui/IconButton';
import { EmptyState } from '../../ui/EmptyState';
import { openFile } from './actions';
import { DiffBody } from './DiffBody';
import { splitPath } from './diff';
import styles from './Git.module.css';
import { tip } from '../../ui/Tooltip';

/** Files whose diffs open with the page; the rest open on a click. */
const OPEN_FILES = 12;

function when(iso: string): string {
  const date = new Date(iso);
  return Number.isNaN(date.getTime())
    ? iso
    : date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}

/** One commit: its message, who made it and when, and every file it changed. */
export function CommitEditor({ root, sha }: { root: string; sha: string }) {
  const [detail, setDetail] = useState<GitCommitDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  /** Files the reader opened or closed, by path. */
  const [opened, setOpened] = useTabState<Record<string, boolean>>('files', {});
  const body = useRef<HTMLDivElement>(null);
  useTabScroll(body, detail !== null);

  useEffect(() => {
    let live = true;
    invoke('git:commitDetail', sha)
      .then((next) => live && setDetail(next))
      .catch((reason: unknown) => live && setError(errorMessage(reason)));
    return () => {
      live = false;
    };
  }, [sha]);

  if (error) return <EmptyState message={error} />;
  if (!detail) return null;
  const additions = detail.files.reduce((sum, file) => sum + file.additions, 0);
  const deletions = detail.files.reduce((sum, file) => sum + file.deletions, 0);

  return (
    <div className={styles.page}>
      <header className={styles.pageHead}>
        <div className={styles.pageTitle}>
          <h2 className={styles.subject}>{detail.subject}</h2>
          <p className={styles.meta}>
            {detail.author} · {when(detail.date)} ·{' '}
            <span className={styles.sha}>{detail.shortSha}</span>
            <IconButton
              label="Copy commit ID"
              size="sm"
              onClick={() => invoke('clipboard:write', detail.sha).catch(notifyError)}
            >
              <Copy size={12} strokeWidth={1.8} />
            </IconButton>
            {detail.merge ? ' · Merge' : ''}
            {detail.pushed ? '' : ' · Not pushed'}
          </p>
          {detail.body ? <pre className={styles.body}>{detail.body}</pre> : null}
        </div>
      </header>
      <div ref={body} className={styles.pageBody}>
        <p className={styles.summary}>
          {detail.files.length} {detail.files.length === 1 ? 'file' : 'files'} changed ·{' '}
          <span className={styles.added}>+{additions}</span>{' '}
          <span className={styles.removed}>−{deletions}</span>
          {detail.merge ? ' · against the first parent' : ''}
        </p>
        {detail.files.map((file, index) => {
          const { name, dir } = splitPath(file.path);
          return (
            <details
              key={file.path}
              className={styles.fileBlock}
              open={opened[file.path] ?? index < OPEN_FILES}
              onToggle={(event) => {
                const { open } = event.currentTarget;
                setOpened((files) => ({ ...files, [file.path]: open }));
              }}
            >
              <summary className={styles.fileHead}>
                <ChevronRight size={12} strokeWidth={2} className={styles.chevron} aria-hidden />
                <span className={styles.code} data-code={file.code} {...tip(changeWord(file.code))}>
                  {file.code}
                </span>
                <span className={styles.fileHeadName}>
                  {name}
                  {dir ? <span className={styles.dim}> {dir}</span> : null}
                  {file.from ? <span className={styles.dim}> from {file.from}</span> : null}
                </span>
                <span className={styles.counts}>
                  <span className={styles.added}>+{file.additions}</span>{' '}
                  <span className={styles.removed}>−{file.deletions}</span>
                </span>
                {file.code !== 'D' ? (
                  <button
                    type="button"
                    className={styles.linkButton}
                    onClick={(event) => {
                      event.preventDefault();
                      openFile(root, file.path);
                    }}
                  >
                    Open file
                  </button>
                ) : null}
              </summary>
              <div className={styles.fileDiff}>
                <DiffBody file={file} />
              </div>
            </details>
          );
        })}
      </div>
    </div>
  );
}
