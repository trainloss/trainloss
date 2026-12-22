import type { GitChange } from '@shared/git';
import { invoke } from '../../lib/bridge';
import { joinPath, separatorOf } from '../../lib/paths';
import { useEditors, type EditorInput } from '../../state/editors';
import { notifyError } from '../../state/notifications';

/** A repository path, which git writes with forward slashes, as a path on this system. */
export function repoPath(root: string, path: string): string {
  return joinPath(root, path.replace(/\/$/, '').split('/').join(separatorOf(root)));
}

export function openFile(root: string, path: string): void {
  useEditors.getState().open({ kind: 'file', path: repoPath(root, path) });
}

/** The page with a change's diff. */
export function changeInput(root: string, change: GitChange, staged: boolean): EditorInput {
  const { path, from } = change;
  return { kind: 'diff', root, path, staged, ...(from ? { from } : {}) };
}

/** Opens what a change row stands for: its diff, or the file itself for a conflict. */
export function openChange(root: string, change: GitChange, staged: boolean): void {
  if (change.code === 'U') {
    openFile(root, change.path);
    return;
  }
  useEditors.getState().open(changeInput(root, change, staged));
}

export function openCommit(root: string, sha: string): void {
  useEditors.getState().open({ kind: 'commit', root, sha });
}

/** Asks before throwing changes away; they cannot be brought back. */
export async function confirmDiscard(paths: string[]): Promise<boolean> {
  const what =
    paths.length === 1 ? `the changes to ${paths[0]}` : `the changes to ${paths.length} files`;
  try {
    const answer = await invoke('dialog:message', {
      message: `Discard ${what}?`,
      detail:
        'Edits go back to what is staged, or else to the last commit. New files are deleted. This cannot be undone.',
      buttons: ['Discard', 'Cancel'],
      defaultId: 1,
      cancelId: 1,
    });
    return answer === 0;
  } catch (error) {
    notifyError(error);
    return false;
  }
}
