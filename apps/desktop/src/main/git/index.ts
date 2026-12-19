import { watch, type FSWatcher } from 'node:fs';
import type {
  GitCommitDetail,
  GitDiffFile,
  GitOverview,
  GitResult,
  UncommittedChoice,
} from '@shared/git';
import { broadcast } from '../broadcast';
import { getSetting } from '../settings';
import { currentWorkspace, onWorkspaceChange } from '../workspace';
import * as repo from './repo';

/**
 * Git for the open folder. The renderer asks for an overview and runs commands; every
 * command answers with a result to show and then announces the change, so each view
 * showing the repository reads it again.
 */

function folder(): string {
  const workspace = currentWorkspace();
  if (!workspace) throw new Error('No folder is open');
  return workspace.root;
}

async function top(): Promise<string> {
  const found = await repo.findRepo(folder());
  if ('fail' in found) throw new Error('This folder is not in a Git repository');
  return found.top;
}

function strings(value: unknown): string[] {
  if (!Array.isArray(value) || !value.every((entry) => typeof entry === 'string')) {
    throw new Error('Expected a list of paths');
  }
  return value;
}

function text(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

/** Runs a command, then tells every window the repository changed. */
async function act(command: () => Promise<GitResult>): Promise<GitResult> {
  try {
    return await command();
  } finally {
    announce();
  }
}

let announceTimer: NodeJS.Timeout | null = null;

function announce(): void {
  if (announceTimer) return;
  announceTimer = setTimeout(() => {
    announceTimer = null;
    broadcast('git:changed', null);
  }, 120);
}

export function gitOverview(): Promise<GitOverview> {
  return repo.overview(currentWorkspace()?.root ?? null);
}

export const gitInit = () =>
  act(async () => {
    const result = await repo.initRepo(folder());
    void watchRepository();
    return result;
  });
export const gitStage = (paths: unknown) =>
  act(async () => repo.stage(await top(), strings(paths)));
export const gitUnstage = (paths: unknown) =>
  act(async () => repo.unstage(await top(), strings(paths)));
export const gitDiscard = (paths: unknown) =>
  act(async () => repo.discard(await top(), strings(paths)));
export const gitCommit = (message: unknown, amend: unknown) =>
  act(() => repo.commit(folder(), text(message), { amend: amend === true }));
export const gitUncommit = () => act(() => repo.uncommit(folder()));
export const gitReword = (sha: unknown, message: unknown) =>
  act(() => repo.reword(folder(), text(sha), text(message)));
export const gitSquash = (count: unknown, message: unknown) =>
  act(() => repo.squash(folder(), typeof count === 'number' ? count : 0, text(message)));
export const gitFetch = () => act(() => repo.fetchAll(folder()));
export const gitPush = () => act(() => repo.push(folder()));
export const gitSwitch = (branch: unknown, remote: unknown) =>
  act(async () => repo.switchBranch(await top(), text(branch), remote === true));
export const gitBranch = (name: unknown) =>
  act(async () => repo.createBranch(await top(), text(name)));
export const gitResolve = (path: unknown) =>
  act(async () => repo.markResolved(await top(), text(path)));
export const gitAbort = () => act(() => repo.abortOperation(folder()));
export const gitContinue = () => act(() => repo.continueOperation(folder()));
export const gitIdentity = (name: unknown, email: unknown, everywhere: unknown) =>
  act(() =>
    repo.setIdentity(
      currentWorkspace()?.root ?? null,
      text(name),
      text(email),
      everywhere === true,
    ),
  );

const CHOICES: readonly string[] = ['stash', 'commit', 'amend'];

/** `choice` is the user's answer to the uncommitted-changes question; null uses the setting. */
export function gitPull(choice: unknown, message: unknown): Promise<GitResult> {
  return act(async () => {
    const picked =
      typeof choice === 'string' && CHOICES.includes(choice)
        ? (choice as UncommittedChoice)
        : await getSetting('git.pullUncommitted');
    return repo.pull(folder(), picked, text(message));
  });
}

export const gitGlobalIdentity = () => repo.globalIdentity();

export async function gitDiff(path: unknown, staged: unknown, from: unknown): Promise<GitDiffFile> {
  return repo.diffFile(
    await top(),
    text(path),
    staged === true ? 'staged' : 'unstaged',
    typeof from === 'string' && from ? from : undefined,
  );
}

export async function gitCommitDetail(sha: unknown): Promise<GitCommitDetail> {
  return repo.commitDetail(await top(), text(sha));
}

// The git folder changes when the user commits, switches or pulls anywhere, the
// terminal included. Objects and logs change with those same commands, so only the
// files that name the state are watched.
const IGNORED = /^(objects|logs|hooks|lfs|modules)[\\/]|\.lock$|^COMMIT_EDITMSG$/;

let gitWatcher: FSWatcher | null = null;

async function watchRepository(): Promise<void> {
  gitWatcher?.close();
  gitWatcher = null;
  const root = currentWorkspace()?.root;
  if (!root) return;
  const found = await repo.findRepo(root);
  // A folder that changed again while git answered has its own watcher coming.
  if ('fail' in found || currentWorkspace()?.root !== root) return;
  try {
    gitWatcher = watch(found.gitDir, { recursive: true }, (_event, name) => {
      if (name && IGNORED.test(name.toString())) return;
      announce();
    });
    gitWatcher.on('error', () => {
      gitWatcher?.close();
      gitWatcher = null;
    });
  } catch {
    // Without a watcher the view still refreshes after its own commands.
  }
}

export function initGit(): void {
  onWorkspaceChange(() => {
    void watchRepository();
    announce();
  });
  void watchRepository();
}
