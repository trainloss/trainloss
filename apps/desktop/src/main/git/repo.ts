import { existsSync } from 'node:fs';
import { readFile, stat, unlink, writeFile } from 'node:fs/promises';
import { isAbsolute, join, relative, resolve } from 'node:path';
import type {
  GitCommitDetail,
  GitDiffFile,
  GitIdentity,
  GitOverview,
  GitResult,
  GitStopped,
  ReadyOverview,
  UncommittedChoice,
} from '@shared/git';
import { firstLine, git, gitMissing, NETWORK_TIMEOUT_MS, type GitOutput } from './exec';
import { addedFileDiff, FIELD, LOG_FORMAT, parseDiff, parseLog, parseStatus } from './parse';

/** How many of the branch's commits the view lists. */
export const LOG_COUNT = 40;
/** How many files of a new folder its page lists. */
const FOLDER_FILES = 500;
const STASH_NOTE = 'TrainLoss: changes put aside for a pull';
/** In the git folder: the stash a pull made, while its merge waits on conflicts. */
const STASH_MARK = 'trainloss-pull-stash';
/** Plain paths in every command's output, never C-quoted. */
const PLAIN = ['-c', 'core.quotePath=false'];
/** Windows allows 32,767 characters in a command; this leaves room for git's own options. */
const PATHS_LENGTH = 24_000;

export interface Repo {
  /** The repository's top folder. */
  top: string;
  gitDir: string;
}

const locks = new Map<string, Promise<unknown>>();

/** Runs commands that change one repository one after another, never at once. */
function locked<T>(top: string, work: () => Promise<T>): Promise<T> {
  const before = locks.get(top) ?? Promise.resolve();
  const next = before.then(work, work);
  locks.set(
    top,
    next.catch(() => undefined),
  );
  return next;
}

/** The repository holding `folder`, or why there is none. */
export async function findRepo(
  folder: string,
): Promise<Repo | { fail: 'no-git'; message: string } | { fail: 'no-repo' }> {
  const result = await git(folder, ['rev-parse', '--show-toplevel', '--absolute-git-dir']);
  if (gitMissing(result)) return { fail: 'no-git', message: 'Git is not installed' };
  if (result.code !== 0) {
    if (/not a git repository/i.test(result.err)) return { fail: 'no-repo' };
    // Most often "detected dubious ownership": git's own words say what to do.
    if (/dubious ownership|safe\.directory/i.test(result.err)) {
      return { fail: 'no-git', message: firstLine(result.err) };
    }
    return { fail: 'no-repo' };
  }
  const [top = '', gitDir = ''] = result.out.trim().split(/\r?\n/);
  return { top: resolve(top), gitDir: resolve(gitDir) };
}

async function stoppedOperation(repo: Repo): Promise<GitStopped | null> {
  const stashed = existsSync(join(repo.gitDir, STASH_MARK));
  const has = (name: string) => existsSync(join(repo.gitDir, name));
  let op: GitStopped['op'] | null = null;
  if (has('rebase-merge') || has('rebase-apply')) op = 'rebase';
  else if (has('MERGE_HEAD')) op = 'merge';
  else if (has('CHERRY_PICK_HEAD')) op = 'cherry-pick';
  else if (has('REVERT_HEAD')) op = 'revert';
  if (!op) return null;
  let what: string | null = null;
  if (op === 'merge') {
    try {
      const message = await readFile(join(repo.gitDir, 'MERGE_MSG'), 'utf8');
      const line = message.split('\n')[0] ?? '';
      const match = /^Merge (?:remote-tracking )?branch '([^']+)'/.exec(line);
      what = match ? match[1]! : line || null;
    } catch {
      what = null;
    }
  }
  return { op, what, stashed };
}

/**
 * The ids of the branch's own commits that no remote-tracking branch holds. Along the
 * first-parent line these always come before the pushed ones: a commit on a remote
 * brings every commit before it.
 */
async function unpushedIds(top: string): Promise<Set<string>> {
  const result = await git(top, [
    'rev-list',
    '--first-parent',
    `--max-count=${LOG_COUNT + 1}`,
    'HEAD',
    '--not',
    '--remotes',
  ]);
  return new Set(result.code === 0 ? result.out.split(/\s+/).filter(Boolean) : []);
}

/**
 * Runs a git command on files, in as many rounds as it takes to name them all. Git reads
 * each name as it is: run[1].log is otherwise a pattern that fits run1.log as well.
 */
async function onPaths(top: string, args: string[], paths: string[]): Promise<GitOutput> {
  const all: GitOutput = { code: 0, out: '', err: '' };
  let rest = paths;
  while (rest.length && all.code === 0) {
    let length = 0;
    const end = rest.findIndex((path) => (length += path.length + 3) > PATHS_LENGTH);
    const round = end === -1 ? rest : rest.slice(0, Math.max(1, end));
    rest = rest.slice(round.length);
    const result = await git(top, ['--literal-pathspecs', ...PLAIN, ...args, '--', ...round]);
    all.code = result.code;
    all.out += result.out;
    all.err += result.err;
  }
  return all;
}

function lines(output: GitOutput): string[] {
  return output.code === 0 ? output.out.split(/\r?\n/).filter(Boolean) : [];
}

export async function overview(folder: string | null): Promise<GitOverview> {
  if (!folder) return { state: 'no-folder' };
  const repo = await findRepo(folder);
  if ('fail' in repo) {
    return repo.fail === 'no-git'
      ? { state: 'no-git', message: repo.message }
      : { state: 'no-repo', folder };
  }
  const { top } = repo;
  const statusOut = await git(top, [
    ...PLAIN,
    // Reading never rewrites the index, so the view's own refresh cannot trigger itself.
    '--no-optional-locks',
    'status',
    '--porcelain=v2',
    '--branch',
    '-z',
    '--untracked-files=normal',
  ]);
  if (statusOut.code !== 0) return { state: 'no-git', message: firstLine(statusOut.err) };
  const status = parseStatus(statusOut.out);
  const unborn = status.oid === null;
  const [unpushed, logOut, remotesOut, branchesOut, identityOut, stopped] = await Promise.all([
    unborn ? Promise.resolve(new Set<string>()) : unpushedIds(top),
    unborn
      ? Promise.resolve<GitOutput>({ code: 0, out: '', err: '' })
      : // The branch's own line: a merge stands for the commits it brought in.
        git(top, ['log', '--first-parent', `-n${LOG_COUNT + 1}`, `--format=${LOG_FORMAT}`, 'HEAD']),
    git(top, ['remote']),
    git(top, ['for-each-ref', '--format=%(refname)', 'refs/heads', 'refs/remotes']),
    git(top, ['config', '--get-regexp', '^user\\.(name|email)$']),
    stoppedOperation(repo),
  ]);
  const commits = parseLog(logOut.out, unpushed);
  const more = commits.length > LOG_COUNT;
  const remotes = lines(remotesOut);
  const upstreamRemote = status.upstream?.split('/')[0];
  remotes.sort((a, b) => {
    const rank = (name: string) => (name === upstreamRemote ? 0 : name === 'origin' ? 1 : 2);
    return rank(a) - rank(b);
  });
  const refs = lines(branchesOut);
  const branches = refs
    .filter((ref) => ref.startsWith('refs/heads/'))
    .map((ref) => ref.slice('refs/heads/'.length));
  const localSet = new Set(branches);
  // Remote branches with no local branch of the same name: switching to one creates it.
  const remoteBranches = refs
    .filter((ref) => ref.startsWith('refs/remotes/') && !ref.endsWith('/HEAD'))
    .map((ref) => ref.slice('refs/remotes/'.length))
    .filter((name) => !localSet.has(name.slice(name.indexOf('/') + 1)));
  const identity = { name: null as string | null, email: null as string | null };
  for (const line of lines(identityOut)) {
    const [key, ...rest] = line.split(' ');
    if (key === 'user.name') identity.name = rest.join(' ') || null;
    if (key === 'user.email') identity.email = rest.join(' ') || null;
  }
  return {
    state: 'ready',
    root: top,
    branch: status.branch,
    head: status.branch === null && status.oid ? status.oid.slice(0, 7) : null,
    unborn,
    // A branch linked to a remote branch that was never fetched or pushed is not
    // published yet.
    upstream: status.tracked ? status.upstream : null,
    remotes,
    ahead: status.ahead,
    behind: status.behind,
    staged: status.staged,
    unstaged: status.unstaged,
    conflicted: status.conflicted,
    commits: commits.slice(0, LOG_COUNT),
    more,
    branches,
    remoteBranches,
    stopped,
    identity,
  };
}

async function ready(folder: string): Promise<ReadyOverview | GitResult> {
  const view = await overview(folder);
  if (view.state === 'ready') return view;
  if (view.state === 'no-git') return { ok: false, message: view.message };
  return { ok: false, message: 'This folder is not in a Git repository' };
}

function isResult(value: ReadyOverview | GitResult): value is GitResult {
  return 'ok' in value;
}

const IDENTITY =
  /Please tell me who you are|Author identity unknown|empty ident name|unable to auto-detect email/i;

function failure(output: GitOutput, fallback: string): GitResult {
  if (IDENTITY.test(output.err)) {
    return { ok: false, message: 'Git needs your name and email for commits', needsIdentity: true };
  }
  return { ok: false, message: firstLine(output.err) || firstLine(output.out) || fallback };
}

function count(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

/** Turns a repository-relative path into one git accepts, refusing any that leave it. */
function safePath(top: string, path: string): string {
  const plain = path.replace(/\\/g, '/').replace(/\/+$/, '');
  if (!plain || isAbsolute(plain) || plain.split('/').includes('..')) {
    throw new Error(`Not a path in the repository: ${path}`);
  }
  const full = resolve(top, plain);
  const back = relative(top, full);
  if (back.startsWith('..') || isAbsolute(back)) throw new Error(`Outside the repository: ${path}`);
  return plain;
}

export async function initRepo(folder: string): Promise<GitResult> {
  let result = await git(folder, ['init', '-b', 'main']);
  // Git before 2.28 has no -b.
  if (result.code !== 0 && /unknown switch|unknown option/i.test(result.err)) {
    result = await git(folder, ['init']);
  }
  return result.code === 0
    ? { ok: true, message: 'Created a Git repository' }
    : failure(result, 'Could not create a repository');
}

export function stage(top: string, paths: string[]): Promise<GitResult> {
  return locked(top, async () => {
    const plain = paths.map((path) => safePath(top, path));
    const result = await onPaths(top, ['add', '-A'], plain);
    return result.code === 0 ? { ok: true, message: 'Staged' } : failure(result, 'Could not stage');
  });
}

export function unstage(top: string, paths: string[]): Promise<GitResult> {
  return locked(top, async () => {
    const plain = paths.map((path) => safePath(top, path));
    const head = await git(top, ['rev-parse', '--verify', '-q', 'HEAD']);
    const result =
      head.code === 0
        ? await onPaths(top, ['restore', '--staged'], plain)
        : await onPaths(top, ['rm', '--cached', '-r', '-q'], plain);
    return result.code === 0
      ? { ok: true, message: 'Unstaged' }
      : failure(result, 'Could not unstage');
  });
}

/** Untracked files under `paths`, ignored ones left out. A repository inside ends in a slash. */
async function untrackedFiles(top: string, paths: string[]): Promise<string[]> {
  const listed = await onPaths(top, ['ls-files', '-z', '--others', '--exclude-standard'], paths);
  return listed.out.split('\0').filter(Boolean);
}

/**
 * Throws away the changes that are not staged. A file git knows goes back to its staged
 * version, which is the last commit's when nothing is staged; a new one is deleted.
 * Ignored files in a new folder stay, and so does a repository of its own.
 */
export function discard(top: string, paths: string[]): Promise<GitResult> {
  return locked(top, async () => {
    const plain = paths.map((path) => safePath(top, path));
    const listed = await onPaths(top, ['ls-files', '-z'], plain);
    if (listed.code !== 0) return failure(listed, 'Could not read the changes');
    const known = new Set(listed.out.split('\0'));
    const edited = plain.filter((path) => known.has(path));
    const added = plain.filter((path) => !known.has(path));
    const restored = await onPaths(top, ['checkout', '-q'], edited);
    if (restored.code !== 0) return failure(restored, 'Could not discard the changes');
    const deleted = await onPaths(top, ['clean', '-f', '-d', '-q'], added);
    if (deleted.code !== 0) return failure(deleted, 'Could not delete the new files');
    const kept = (await untrackedFiles(top, added)).filter((path) => path.endsWith('/'));
    if (kept.length) {
      const name = kept[0]!.slice(0, -1);
      return { ok: false, message: `${name} is a Git repository of its own, so it was kept` };
    }
    return {
      ok: true,
      message:
        paths.length === 1 ? 'Changes discarded' : `Discarded ${count(paths.length, 'change')}`,
    };
  });
}

async function stagedCount(top: string): Promise<number> {
  const names = await git(top, ['diff', '--cached', '--name-only', '-z']);
  return names.out.split('\0').filter(Boolean).length;
}

/**
 * Commits what is staged, or every change when nothing is. With `amend`, the newest
 * commit takes the staged changes and the new message instead.
 */
export function commit(
  folder: string,
  message: string,
  options: { amend?: boolean } = {},
): Promise<GitResult> {
  return (async () => {
    const view = await ready(folder);
    if (isResult(view)) return view;
    return locked(view.root, async () => {
      const text = message.trim();
      if (!text) return { ok: false, message: 'Write a commit message first' };
      if (view.conflicted.length) {
        return { ok: false, message: 'Resolve the conflicts before committing' };
      }
      if (options.amend) {
        const newest = view.commits[0];
        if (!newest) return { ok: false, message: 'There is no commit to change' };
        if (newest.pushed) return { ok: false, message: 'The newest commit is already pushed' };
      } else if (!view.staged.length) {
        if (!view.unstaged.length) return { ok: false, message: 'Nothing to commit' };
        const add = await git(view.root, ['add', '-A']);
        if (add.code !== 0) return failure(add, 'Could not stage the changes');
      }
      const files = await stagedCount(view.root);
      const result = await git(
        view.root,
        ['commit', '-q', ...(options.amend ? ['--amend'] : []), '-F', '-'],
        { input: text },
      );
      if (result.code !== 0) return failure(result, 'Could not commit');
      if (options.amend) return { ok: true, message: 'Updated the last commit' };
      return { ok: true, message: `Committed ${count(files, 'file')}` };
    });
  })();
}

/** Why the newest commit cannot be rewritten, or null when it can. */
function rewriteBlock(view: ReadyOverview, sha?: string): string | null {
  const newest = view.commits[0];
  if (!newest) return 'There is no commit yet';
  if (sha && newest.sha !== sha)
    return 'A newer commit landed. Look again before changing this one.';
  if (newest.pushed) return 'That commit is already pushed';
  if (view.stopped) return `Finish or abort the ${view.stopped.op} first`;
  return null;
}

/**
 * Undoes the newest commit. What it changed comes back as staged changes, ready to be
 * committed again, and anything staged before stays staged.
 */
export function uncommit(folder: string): Promise<GitResult> {
  return (async () => {
    const view = await ready(folder);
    if (isResult(view)) return view;
    return locked(view.root, async () => {
      const blocked = rewriteBlock(view);
      if (blocked) return { ok: false, message: blocked };
      if (view.commits[0]!.merge)
        return { ok: false, message: 'A merge commit cannot be undone here' };
      const parent = await git(view.root, ['rev-parse', '--verify', '-q', 'HEAD~1']);
      if (parent.code !== 0) return { ok: false, message: 'The first commit cannot be undone' };
      const reset = await git(view.root, ['reset', '-q', '--soft', parent.out.trim()]);
      return reset.code === 0
        ? { ok: true, message: 'Commit undone' }
        : failure(reset, 'Could not undo the commit');
    });
  })();
}

async function authorEnv(top: string, sha: string): Promise<NodeJS.ProcessEnv> {
  const out = await git(top, ['log', '-1', `--format=%an${'%x1f'}%ae${'%x1f'}%aI`, sha]);
  const [name = '', email = '', date = ''] = out.out.trim().split(FIELD);
  return name ? { GIT_AUTHOR_NAME: name, GIT_AUTHOR_EMAIL: email, GIT_AUTHOR_DATE: date } : {};
}

/**
 * Gives the newest commit a new message. The commit is written again with the same tree,
 * parents and author, and the branch moves to it; the index and the folder stay as they are.
 */
export function reword(folder: string, sha: string, message: string): Promise<GitResult> {
  return (async () => {
    const view = await ready(folder);
    if (isResult(view)) return view;
    return locked(view.root, async () => {
      const text = message.trim();
      if (!text) return { ok: false, message: 'A commit needs a message' };
      const blocked = rewriteBlock(view, sha);
      if (blocked) return { ok: false, message: blocked };
      const parents = await git(view.root, ['log', '-1', '--format=%P', sha]);
      const made = await git(
        view.root,
        [
          'commit-tree',
          `${sha}^{tree}`,
          ...parents.out
            .trim()
            .split(' ')
            .filter(Boolean)
            .flatMap((parent) => ['-p', parent]),
          '-F',
          '-',
        ],
        { input: text, env: await authorEnv(view.root, sha) },
      );
      if (made.code !== 0) return failure(made, 'Could not write the commit');
      const moved = await git(view.root, ['reset', '--soft', made.out.trim()]);
      return moved.code === 0
        ? { ok: true, message: 'Message changed' }
        : failure(moved, 'Could not move the branch');
    });
  })();
}

/**
 * Folds the newest `count` unpushed commits into one with `message`. The new commit has
 * the newest commit's tree, so the folder and the index are left exactly as they were.
 */
export function squash(folder: string, howMany: number, message: string): Promise<GitResult> {
  return (async () => {
    const view = await ready(folder);
    if (isResult(view)) return view;
    return locked(view.root, async () => {
      const text = message.trim();
      if (!text) return { ok: false, message: 'A commit needs a message' };
      if (view.stopped)
        return { ok: false, message: `Finish or abort the ${view.stopped.op} first` };
      const folded = view.commits.slice(0, howMany);
      if (howMany < 2 || folded.length < howMany)
        return { ok: false, message: 'Pick two or more commits' };
      if (folded.some((entry) => entry.pushed))
        return { ok: false, message: 'Pushed commits cannot be folded' };
      if (folded.some((entry) => entry.merge))
        return { ok: false, message: 'Merge commits cannot be folded' };
      const oldest = folded[folded.length - 1]!;
      const base = await git(view.root, ['rev-parse', '--verify', '-q', `${oldest.sha}~1`]);
      const made = await git(
        view.root,
        [
          'commit-tree',
          'HEAD^{tree}',
          ...(base.code === 0 ? ['-p', base.out.trim()] : []),
          '-F',
          '-',
        ],
        { input: text },
      );
      if (made.code !== 0) return failure(made, 'Could not write the commit');
      const moved = await git(view.root, ['reset', '--soft', made.out.trim()]);
      if (moved.code !== 0) return failure(moved, 'Could not move the branch');
      return { ok: true, message: `Folded ${count(howMany, 'commit')} into one` };
    });
  })();
}

export async function fetchAll(folder: string): Promise<GitResult> {
  const view = await ready(folder);
  if (isResult(view)) return view;
  if (!view.remotes.length) return { ok: false, message: 'This repository has no remote' };
  const result = await git(view.root, ['fetch', '--all', '--prune'], {
    timeout: NETWORK_TIMEOUT_MS,
  });
  return result.code === 0 ? { ok: true, message: 'Fetched' } : failure(result, 'Could not fetch');
}

/** The remote and the branch on it that the current branch is linked to. */
async function link(top: string, branch: string): Promise<{ remote: string; name: string } | null> {
  const remote = await git(top, ['config', '--get', `branch.${branch}.remote`]);
  const merge = await git(top, ['config', '--get', `branch.${branch}.merge`]);
  if (remote.code !== 0 || merge.code !== 0) return null;
  return { remote: remote.out.trim(), name: merge.out.trim().replace(/^refs\/heads\//, '') };
}

async function stashSha(top: string): Promise<string | null> {
  const out = await git(top, ['rev-parse', '--verify', '-q', 'stash@{0}']);
  return out.code === 0 ? out.out.trim() : null;
}

/** Puts back changes a pull set aside. Returns a note for the result message. */
async function restoreStash(repo: Repo, sha: string): Promise<string> {
  const list = await git(repo.top, ['stash', 'list', '--format=%H']);
  const index = lines(list).indexOf(sha);
  if (index === -1) return '';
  const applied = await git(repo.top, ['stash', 'apply', '--index', `stash@{${index}}`]);
  if (applied.code !== 0) {
    // Without --index when the staged state cannot come back as it was.
    const plain = await git(repo.top, ['stash', 'apply', `stash@{${index}}`]);
    if (plain.code !== 0) {
      return `Your uncommitted changes clashed with the pull. They are kept in the stash ("${STASH_NOTE}").`;
    }
  }
  await git(repo.top, ['stash', 'drop', '-q', `stash@{${index}}`]);
  return '';
}

async function restoreMarkedStash(repo: Repo): Promise<string> {
  const mark = join(repo.gitDir, STASH_MARK);
  let sha: string;
  try {
    sha = (await readFile(mark, 'utf8')).trim();
  } catch {
    return '';
  }
  await unlink(mark).catch(() => undefined);
  return sha ? restoreStash(repo, sha) : '';
}

function joinNotes(...notes: string[]): string {
  return notes.filter(Boolean).join('. ');
}

/**
 * Fetches the upstream branch and merges it in. Uncommitted changes are put aside in a
 * stash and brought back after, committed first, or folded into the newest commit, as
 * `choice` says. A merge that stops on conflicts stays in progress for the user to
 * resolve, finish or abort.
 */
export function pull(
  folder: string,
  choice: UncommittedChoice | 'ask',
  message = '',
): Promise<GitResult> {
  return (async () => {
    const repo = await findRepo(folder);
    if ('fail' in repo) return { ok: false, message: 'This folder is not in a Git repository' };
    const view = await ready(folder);
    if (isResult(view)) return view;
    if (view.stopped) return { ok: false, message: `Finish or abort the ${view.stopped.op} first` };
    if (!view.branch) return { ok: false, message: 'Switch to a branch before pulling' };
    const linked = await link(view.root, view.branch);
    if (!linked) {
      return {
        ok: false,
        message: view.remotes.length
          ? `${view.branch} is not linked to a remote branch yet. Push it first.`
          : 'This repository has no remote',
      };
    }
    const changed = view.staged.length + view.unstaged.length + view.conflicted.length;
    if (view.conflicted.length) return { ok: false, message: 'Resolve the conflicts first' };
    const newest = view.commits[0];
    if (changed && choice === 'ask') {
      return {
        ok: false,
        message: `${count(changed, 'file')} ${changed === 1 ? 'has' : 'have'} uncommitted changes`,
        ask: { files: changed, canAmend: Boolean(newest && !newest.pushed) },
      };
    }

    const fetched = await git(view.root, ['fetch', linked.remote], { timeout: NETWORK_TIMEOUT_MS });
    if (fetched.code !== 0) return failure(fetched, `Could not fetch ${linked.remote}`);
    const upstream = `${linked.remote}/${linked.name}`;
    const exists = await git(view.root, [
      'rev-parse',
      '--verify',
      '-q',
      `refs/remotes/${upstream}`,
    ]);
    if (exists.code !== 0)
      return { ok: false, message: `${linked.remote} has no ${linked.name} branch` };
    // A branch with no commit yet takes every commit of the upstream.
    const range = view.unborn ? upstream : `HEAD..${upstream}`;
    const behind = Number((await git(view.root, ['rev-list', '--count', range])).out.trim()) || 0;
    if (behind === 0) return { ok: true, message: `Up to date with ${upstream}` };

    return locked(view.root, async () => {
      let stash: string | null = null;
      if (changed) {
        if (choice === 'commit') {
          const text = message.trim();
          if (!text) return { ok: false, message: 'Write a commit message first' };
          const add = await git(view.root, ['add', '-A']);
          if (add.code !== 0) return failure(add, 'Could not stage the changes');
          const made = await git(view.root, ['commit', '-q', '-F', '-'], { input: text });
          if (made.code !== 0) return failure(made, 'Could not commit the changes');
        } else if (choice === 'amend') {
          if (!newest || newest.pushed)
            return { ok: false, message: 'The newest commit is already pushed' };
          const add = await git(view.root, ['add', '-A']);
          if (add.code !== 0) return failure(add, 'Could not stage the changes');
          const made = await git(view.root, ['commit', '-q', '--amend', '--no-edit']);
          if (made.code !== 0) return failure(made, 'Could not add the changes to the last commit');
        } else {
          const put = await git(view.root, ['stash', 'push', '-u', '-q', '-m', STASH_NOTE]);
          if (put.code !== 0) return failure(put, 'Could not put the changes aside');
          stash = await stashSha(view.root);
        }
      }
      const pulled = `Pulled ${count(behind, 'commit')} from ${upstream}`;
      const merged = await git(view.root, ['merge', '--no-edit', upstream]);
      if (merged.code === 0) {
        const note = stash ? await restoreStash(repo, stash) : '';
        return { ok: true, message: joinNotes(pulled, note) };
      }
      const conflicts = lines(
        await git(view.root, [...PLAIN, 'diff', '--name-only', '--diff-filter=U']),
      );
      if (conflicts.length) {
        if (stash) await writeFile(join(repo.gitDir, STASH_MARK), stash, 'utf8');
        return {
          ok: false,
          message: `The pull stopped on conflicts in ${count(conflicts.length, 'file')}`,
          conflicts,
        };
      }
      if (existsSync(join(repo.gitDir, 'MERGE_HEAD'))) await git(view.root, ['merge', '--abort']);
      const note = stash ? await restoreStash(repo, stash) : '';
      const failed = failure(merged, 'The merge failed');
      return { ...failed, message: joinNotes(failed.message, note) };
    });
  })();
}

/** Sends the branch to its upstream, linking it to one of the same name the first time. */
export async function push(folder: string): Promise<GitResult> {
  const view = await ready(folder);
  if (isResult(view)) return view;
  if (!view.branch) return { ok: false, message: 'Switch to a branch before pushing' };
  if (view.unborn) return { ok: false, message: 'Make a commit before pushing' };
  const linked = await link(view.root, view.branch);
  const remote = linked?.remote ?? view.remotes[0];
  if (!remote) return { ok: false, message: 'This repository has no remote' };
  const args = linked
    ? ['push', linked.remote, `HEAD:refs/heads/${linked.name}`]
    : ['push', '-u', remote, view.branch];
  const target = linked ? `${linked.remote}/${linked.name}` : `${remote}/${view.branch}`;
  if (linked && view.ahead === 0 && view.behind === 0 && view.upstream) {
    return { ok: true, message: `Up to date with ${target}` };
  }
  const result = await git(view.root, args, { timeout: NETWORK_TIMEOUT_MS });
  if (result.code !== 0) {
    if (/\[rejected\]|non-fast-forward|fetch first/i.test(result.err)) {
      return { ok: false, message: `${target} has commits this branch does not. Pull first.` };
    }
    return failure(result, `Could not push to ${remote}`);
  }
  return {
    ok: true,
    message:
      linked && view.ahead
        ? `Pushed ${count(view.ahead, 'commit')} to ${target}`
        : `Pushed ${view.branch} to ${target}`,
  };
}

/** Switches branches. A remote branch such as origin/dev gets a local branch that tracks it. */
export function switchBranch(top: string, branch: string, remote = false): Promise<GitResult> {
  return locked(top, async () => {
    if (!branch || branch.startsWith('-')) return { ok: false, message: 'Not a branch name' };
    const result = await git(top, remote ? ['switch', '--track', branch] : ['switch', branch]);
    const name = remote ? branch.slice(branch.indexOf('/') + 1) : branch;
    return result.code === 0
      ? { ok: true, message: `Switched to ${name}` }
      : failure(result, `Could not switch to ${name}`);
  });
}

export function createBranch(top: string, name: string): Promise<GitResult> {
  return locked(top, async () => {
    const trimmed = name.trim();
    const check = await git(top, ['check-ref-format', '--branch', trimmed]);
    if (!trimmed || trimmed.startsWith('-') || check.code !== 0) {
      return { ok: false, message: `"${trimmed}" is not a valid branch name` };
    }
    const result = await git(top, ['switch', '-c', trimmed]);
    return result.code === 0
      ? { ok: true, message: `Created ${trimmed}` }
      : failure(result, 'Could not create the branch');
  });
}

export function markResolved(top: string, path: string): Promise<GitResult> {
  return locked(top, async () => {
    const plain = safePath(top, path);
    const text = await readFile(join(top, plain), 'utf8').catch(() => '');
    if (/^<{7} |^>{7} /m.test(text)) {
      return { ok: false, message: `${plain} still has conflict markers` };
    }
    const result = await onPaths(top, ['add'], [plain]);
    return result.code === 0
      ? { ok: true, message: 'Marked as resolved' }
      : failure(result, 'Could not mark it resolved');
  });
}

const ABORT: Record<GitStopped['op'], string[]> = {
  merge: ['merge', '--abort'],
  rebase: ['rebase', '--abort'],
  'cherry-pick': ['cherry-pick', '--abort'],
  revert: ['revert', '--abort'],
};

const CONTINUE: Record<GitStopped['op'], string[]> = {
  // Strip the commented "# Conflicts:" lines git leaves in the prepared message.
  merge: ['commit', '--no-edit', '--cleanup=strip'],
  rebase: ['rebase', '--continue'],
  'cherry-pick': ['cherry-pick', '--continue'],
  revert: ['revert', '--continue'],
};

/** Ends a stopped merge, rebase, cherry-pick or revert, as if it never started. */
export async function abortOperation(folder: string): Promise<GitResult> {
  const repo = await findRepo(folder);
  if ('fail' in repo) return { ok: false, message: 'This folder is not in a Git repository' };
  return locked(repo.top, async () => {
    const stopped = await stoppedOperation(repo);
    if (!stopped) return { ok: true, message: 'Nothing to abort' };
    const result = await git(repo.top, ABORT[stopped.op]);
    if (result.code !== 0) return failure(result, `Could not abort the ${stopped.op}`);
    const note = await restoreMarkedStash(repo);
    return { ok: true, message: joinNotes(`Aborted the ${stopped.op}`, note) };
  });
}

/** Completes a stopped operation once every conflict is resolved and staged. */
export async function continueOperation(folder: string): Promise<GitResult> {
  const repo = await findRepo(folder);
  if ('fail' in repo) return { ok: false, message: 'This folder is not in a Git repository' };
  return locked(repo.top, async () => {
    const stopped = await stoppedOperation(repo);
    if (!stopped) return { ok: true, message: 'Nothing to finish' };
    const unresolved = lines(
      await git(repo.top, [...PLAIN, 'diff', '--name-only', '--diff-filter=U']),
    );
    if (unresolved.length) {
      return {
        ok: false,
        message: `${count(unresolved.length, 'file')} still in conflict`,
        conflicts: unresolved,
      };
    }
    // The commit messages git prepared are kept as they are.
    const result = await git(repo.top, ['-c', 'core.editor=true', ...CONTINUE[stopped.op]], {
      env: { GIT_EDITOR: 'true' },
    });
    if (result.code !== 0) return failure(result, `Could not finish the ${stopped.op}`);
    const note = await restoreMarkedStash(repo);
    return { ok: true, message: joinNotes(`Finished the ${stopped.op}`, note) };
  });
}

/** The name and email git uses in every repository, unless one sets its own. */
export async function globalIdentity(): Promise<GitIdentity> {
  const out = await git(process.cwd(), [
    'config',
    '--global',
    '--get-regexp',
    '^user\\.(name|email)$',
  ]);
  const identity: GitIdentity = { name: null, email: null };
  for (const line of lines(out)) {
    const [key, ...rest] = line.split(' ');
    if (key === 'user.name') identity.name = rest.join(' ') || null;
    if (key === 'user.email') identity.email = rest.join(' ') || null;
  }
  return identity;
}

export async function setIdentity(
  folder: string | null,
  name: string,
  email: string,
  everywhere: boolean,
): Promise<GitResult> {
  const cleanName = name.trim();
  const cleanEmail = email.trim();
  if (!cleanName || !cleanEmail) return { ok: false, message: 'Enter both a name and an email' };
  const scope = everywhere ? ['--global'] : [];
  const cwd = folder ?? process.cwd();
  for (const [key, value] of [
    ['user.name', cleanName],
    ['user.email', cleanEmail],
  ] as const) {
    const result = await git(cwd, ['config', ...scope, key, value]);
    if (result.code !== 0) return failure(result, 'Could not save the identity');
  }
  return { ok: true, message: 'Saved' };
}

function looksBinary(buffer: Buffer): boolean {
  return buffer.subarray(0, 8000).includes(0);
}

function emptyDiff(path: string, code: GitDiffFile['code']): GitDiffFile {
  return { path, code, additions: 0, deletions: 0, binary: false, patch: '', cut: false };
}

/** The diff of one changed file: staged against HEAD, or the folder against the index. */
export async function diffFile(
  top: string,
  path: string,
  kind: 'staged' | 'unstaged',
  from?: string,
): Promise<GitDiffFile> {
  const plain = safePath(top, path);
  const paths = from ? [safePath(top, from), plain] : [plain];
  if (kind === 'unstaged') {
    const tracked = await onPaths(top, ['ls-files', '--error-unmatch'], [plain]);
    if (tracked.code !== 0) {
      const full = join(top, plain);
      const info = await stat(full).catch(() => null);
      if (!info) return emptyDiff(plain, 'D');
      if (info.isDirectory()) {
        const files = await untrackedFiles(top, [plain]);
        const folder = { files: files.slice(0, FOLDER_FILES), total: files.length };
        return { ...emptyDiff(plain, '?'), folder };
      }
      const buffer = await readFile(full);
      if (looksBinary(buffer)) return { ...emptyDiff(plain, '?'), binary: true };
      return addedFileDiff(plain, buffer.toString('utf8'));
    }
  }
  const result = await onPaths(
    top,
    [
      'diff',
      '--no-color',
      '--no-ext-diff',
      '--find-renames',
      ...(kind === 'staged' ? ['--cached'] : []),
    ],
    paths,
  );
  const files = parseDiff(result.out);
  return files.find((file) => file.path === plain) ?? files[0] ?? emptyDiff(plain, 'M');
}

export async function commitDetail(top: string, sha: string): Promise<GitCommitDetail> {
  if (!/^[0-9a-f]{4,64}$/i.test(sha)) throw new Error('Not a commit id');
  const format = ['%H', '%h', '%s', '%an', '%aI', '%P', '%ae', '%b'].join('%x1f');
  const meta = await git(top, ['log', '-1', `--format=${format}`, sha]);
  if (meta.code !== 0) throw new Error(firstLine(meta.err) || 'No such commit');
  const [
    full = '',
    shortSha = '',
    subject = '',
    author = '',
    date = '',
    parentText = '',
    email = '',
    ...body
  ] = meta.out.replace(/\n$/, '').split(FIELD);
  const parents = parentText.split(' ').filter(Boolean);
  const diff = parents.length
    ? await git(top, [
        ...PLAIN,
        'diff',
        '--no-color',
        '--no-ext-diff',
        '--find-renames',
        parents[0]!,
        full,
      ])
    : await git(top, [
        ...PLAIN,
        'diff-tree',
        '-p',
        '--root',
        '--no-color',
        '--no-ext-diff',
        '--find-renames',
        full,
      ]);
  const containing = await git(top, ['branch', '-r', '--contains', full]);
  return {
    sha: full,
    shortSha,
    subject,
    author,
    date,
    email,
    body: body.join(FIELD).trim(),
    parents,
    merge: parents.length > 1,
    pushed: lines(containing).length > 0,
    files: parseDiff(diff.out),
  };
}
