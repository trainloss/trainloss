/**
 * The project's Git repository as the Source Control view shows it. Everything is read
 * from the one checkout in the open folder; nothing is committed, pushed or fetched
 * unless the user asks.
 */

/** A file's state in `git status`: modified, added, deleted, renamed, copied, type
 *  changed, unmerged (in conflict) or untracked. */
export type GitChangeCode = 'M' | 'A' | 'D' | 'R' | 'C' | 'T' | 'U' | '?';

export interface GitChange {
  /** Relative to the repository root, with forward slashes. */
  path: string;
  code: GitChangeCode;
  /** The old path of a rename or copy. */
  from?: string;
}

export interface GitCommit {
  sha: string;
  shortSha: string;
  subject: string;
  /** The description under the subject; empty when the commit has none. */
  body: string;
  author: string;
  /** ISO 8601. */
  date: string;
  /** Has more than one parent. */
  merge: boolean;
  /** A remote branch has it, so changing it would rewrite published history. In a
   *  repository without remotes nothing is pushed. */
  pushed: boolean;
}

/** A merge, rebase, cherry-pick or revert that stopped halfway, usually on conflicts. */
export interface GitStopped {
  op: 'merge' | 'rebase' | 'cherry-pick' | 'revert';
  /** What is being merged in, when git recorded it. */
  what: string | null;
  /** Uncommitted changes TrainLoss put aside for a pull; they come back when the
   *  merge is finished or aborted. */
  stashed: boolean;
}

export interface GitIdentity {
  name: string | null;
  email: string | null;
}

export type GitOverview =
  | { state: 'no-git'; message: string }
  | { state: 'no-folder' }
  | { state: 'no-repo'; folder: string }
  | {
      state: 'ready';
      /** The repository's top folder, which may hold the open folder. */
      root: string;
      /** The checked-out branch; null when HEAD is detached. */
      branch: string | null;
      /** HEAD's short id, for a detached HEAD. */
      head: string | null;
      /** No commit yet. */
      unborn: boolean;
      /** The branch's upstream, such as origin/main. */
      upstream: string | null;
      /** Remotes the repository knows, the one push would use first. */
      remotes: string[];
      /** Commits on the branch that the upstream does not have, as of the last fetch. */
      ahead: number;
      /** Commits on the upstream that the branch does not have, as of the last fetch. */
      behind: number;
      staged: GitChange[];
      unstaged: GitChange[];
      conflicted: GitChange[];
      /** The branch's recent commits, newest first. */
      commits: GitCommit[];
      /** Commits the branch has beyond the ones shown. */
      more: boolean;
      /** Local branches. */
      branches: string[];
      /** Remote branches without a local one of the same name, such as origin/dev. */
      remoteBranches: string[];
      stopped: GitStopped | null;
      identity: GitIdentity;
    };

export type ReadyOverview = Extract<GitOverview, { state: 'ready' }>;

/** What a pull does with uncommitted changes. */
export type UncommittedChoice = 'stash' | 'commit' | 'amend';

export interface GitResult {
  ok: boolean;
  message: string;
  /** Files in conflict when a merge stopped on them. */
  conflicts?: string[];
  /** The pull found uncommitted changes and Settings say ask: nothing ran yet. */
  ask?: { files: number; canAmend: boolean };
  /** Commits need a name and email, and git has none. */
  needsIdentity?: boolean;
}

export interface GitDiffFile {
  path: string;
  from?: string;
  code: GitChangeCode;
  additions: number;
  deletions: number;
  binary: boolean;
  /** Unified diff text with hunks, without the file header lines. Empty for binary. */
  patch: string;
  /** The patch was cut short because it was too long to show. */
  cut: boolean;
  /** For a folder git does not know yet: its files, or the first of very many. */
  folder?: { files: string[]; total: number };
}

export interface GitCommitDetail extends GitCommit {
  email: string;
  parents: string[];
  files: GitDiffFile[];
}

/** A commit's whole message: the subject, then the description when it has one. */
export function commitMessage(commit: GitCommit): string {
  return commit.body ? `${commit.subject}\n\n${commit.body}` : commit.subject;
}

/** Whether the newest commit can still take changes: not pushed, not a merge, nothing stopped. */
export function canAmend(overview: ReadyOverview): boolean {
  const newest = overview.commits[0];
  return Boolean(newest && !newest.pushed && !newest.merge && !overview.stopped);
}

/** The newest commits a squash may fold: unpushed and not merges, newest first. */
export function foldableCount(overview: ReadyOverview): number {
  let count = 0;
  for (const commit of overview.commits) {
    if (commit.pushed || commit.merge) break;
    count += 1;
  }
  return count;
}

/** What to unstage to undo a staged change: for a rename, the old path as well as the new. */
export function stagedPaths(change: Pick<GitChange, 'path' | 'code' | 'from'>): string[] {
  return change.code === 'R' && change.from ? [change.from, change.path] : [change.path];
}

/** All changes, each path once, conflicts first. */
export function allChanges(overview: ReadyOverview): GitChange[] {
  const seen = new Set<string>();
  const out: GitChange[] = [];
  for (const change of [...overview.conflicted, ...overview.staged, ...overview.unstaged]) {
    if (seen.has(change.path)) continue;
    seen.add(change.path);
    out.push(change);
  }
  return out;
}

const WORDS: Record<GitChangeCode, string> = {
  M: 'Modified',
  A: 'Added',
  D: 'Deleted',
  R: 'Renamed',
  C: 'Copied',
  T: 'Type changed',
  U: 'Conflict',
  '?': 'Untracked',
};

export function changeWord(code: GitChangeCode): string {
  return WORDS[code];
}
