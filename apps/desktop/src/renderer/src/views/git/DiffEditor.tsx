import { FileText, Minus, Plus, Undo2 } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { changeWord, stagedPaths, type GitDiffFile } from '@shared/git';
import { errorMessage, invoke, subscribe } from '../../lib/bridge';
import { editorId, useEditors } from '../../state/editors';
import { runGit, useGit } from '../../state/git';
import { useTabScroll } from '../../state/tab-memory';
import { Button } from '../../ui/Button';
import { EmptyState } from '../../ui/EmptyState';
import { changeInput, confirmDiscard, openFile as openRepoFile } from './actions';
import { DiffBody } from './DiffBody';
import { splitPath } from './diff';
import { FolderBody } from './FolderBody';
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
  const body = useRef<HTMLDivElement>(null);
  useTabScroll(body, file !== null);
  const overview = useGit((state) => state.overview);
  const sides = overview?.state === 'ready' && overview.root === root ? overview : null;
  // Git lists a new folder in place of the files in it.
  const changeOn = (side: boolean) =>
    sides?.[side ? 'staged' : 'unstaged'].find(
      (change) =>
        change.path === path || (change.path.endsWith('/') && path.startsWith(change.path)),
    );
  const change = changeOn(staged);
  const moved = change ? undefined : changeOn(!staged);

  // Staging or unstaging the file, here or anywhere else, takes its tab along.
  useEffect(() => {
    if (!moved) return;
    useEditors
      .getState()
      .replace(editorId({ kind: 'diff', root, path, staged }), changeInput(root, moved, !staged));
  }, [moved, root, path, staged]);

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
            {staged ? 'Staged' : 'Not staged'}
            {change ? ` · ${changeWord(change.code)}` : ''}
            {change && from ? ` from ${from}` : ''}
            {change && file.folder
              ? ` · ${file.folder.total.toLocaleString()} ${file.folder.total === 1 ? 'file' : 'files'}`
              : ''}
            {change && !file.binary && !file.folder ? (
              <>
                {' · '}
                <span className={styles.added}>+{file.additions}</span>{' '}
                <span className={styles.removed}>−{file.deletions}</span>
              </>
            ) : null}
          </p>
        </div>
        <div className={styles.pageActions}>
          {file.code !== 'D' && !file.folder ? (
            <Button onClick={openFile}>
              <FileText size={14} strokeWidth={1.8} aria-hidden /> Open file
            </Button>
          ) : null}
          {!change ? null : staged ? (
            <Button
              onClick={() =>
                void runGit('Unstaging', () => invoke('git:unstage', stagedPaths(change)))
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
      <div ref={body} className={styles.pageBody}>
        {sides && !change ? (
          <p className={styles.diffNote}>
            {sides.conflicted.some((entry) => entry.path === path)
              ? 'This file is in conflict. Open it to choose the lines to keep.'
              : staged
                ? 'No staged changes left.'
                : 'No changes left to stage.'}
          </p>
        ) : file.folder ? (
          <FolderBody root={root} path={path} folder={file.folder} />
        ) : (
          <DiffBody file={file} />
        )}
      </div>
    </div>
  );
}
