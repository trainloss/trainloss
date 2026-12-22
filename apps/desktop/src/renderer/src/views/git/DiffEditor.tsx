import { FileText, Minus, Plus, Undo2 } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { changeWord, stagedPaths, type GitDiffFile } from '@shared/git';
import { errorMessage, invoke, subscribe } from '../../lib/bridge';
import { runGit } from '../../state/git';
import { Button } from '../../ui/Button';
import { EmptyState } from '../../ui/EmptyState';
import { confirmDiscard, openFile as openRepoFile } from './actions';
import { DiffBody } from './DiffBody';
import { splitPath } from './diff';
import styles from './Git.module.css';

interface DiffEditorProps {
  root: string;
  path: string;
  staged: boolean;
  from?: string;
}

/** One file's uncommitted changes, kept current as the file and the index change. */
export function DiffEditor({ root, path, staged, from }: DiffEditorProps) {
  const [file, setFile] = useState<GitDiffFile | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    invoke('git:diff', path, staged, from ?? null)
      .then((next) => {
        setFile(next);
        setError(null);
      })
      .catch((reason: unknown) => setError(errorMessage(reason)));
  }, [path, staged, from]);

  useEffect(() => {
    load();
    let timer: ReturnType<typeof setTimeout> | null = null;
    const soon = () => {
      if (timer) clearTimeout(timer);
      timer = setTimeout(load, 250);
    };
    const offGit = subscribe('git:changed', soon);
    const offFiles = subscribe('fs:changed', soon);
    return () => {
      if (timer) clearTimeout(timer);
      offGit();
      offFiles();
    };
  }, [load]);

  if (error) return <EmptyState message={error} />;
  if (!file) return null;
  const { name, dir } = splitPath(path);
  const openFile = () => openRepoFile(root, path);

  return (
    <div className={styles.page}>
      <header className={styles.pageHead}>
        <div className={styles.pageTitle}>
          <h2 className={styles.fileName}>
            {name}
            {dir ? <span className={styles.dim}> {dir}</span> : null}
          </h2>
          <p className={styles.meta}>
            {staged ? 'Staged' : 'Not staged'} · {changeWord(file.code)}
            {from ? ` from ${from}` : ''}
            {!file.binary ? (
              <>
                {' · '}
                <span className={styles.added}>+{file.additions}</span>{' '}
                <span className={styles.removed}>−{file.deletions}</span>
              </>
            ) : null}
          </p>
        </div>
        <div className={styles.pageActions}>
          {file.code !== 'D' ? (
            <Button onClick={openFile}>
              <FileText size={14} strokeWidth={1.8} aria-hidden /> Open file
            </Button>
          ) : null}
          {staged ? (
            <Button
              onClick={() =>
                void runGit('Unstaging', () =>
                  invoke('git:unstage', stagedPaths({ path, code: file.code, from })),
                )
              }
            >
              <Minus size={14} strokeWidth={1.8} aria-hidden /> Unstage
            </Button>
          ) : (
            <>
              <Button
                variant="danger"
                onClick={() => {
                  void confirmDiscard([path]).then((yes) => {
                    if (yes) void runGit('Discarding', () => invoke('git:discard', [path]));
                  });
                }}
              >
                <Undo2 size={14} strokeWidth={1.8} aria-hidden /> Discard
              </Button>
              <Button
                variant="primary"
                onClick={() => void runGit('Staging', () => invoke('git:stage', [path]))}
              >
                <Plus size={14} strokeWidth={1.8} aria-hidden /> Stage
              </Button>
            </>
          )}
        </div>
      </header>
      <div className={styles.pageBody}>
        <DiffBody file={file} />
      </div>
    </div>
  );
}
