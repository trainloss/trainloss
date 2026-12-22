import { create } from 'zustand';
import {
  canAmend,
  commitMessage,
  type GitCommit,
  type GitOverview,
  type GitResult,
  type ReadyOverview,
} from '@shared/git';
import { errorMessage, invoke, subscribe } from '../lib/bridge';
import { notify } from './notifications';

interface GitState {
  overview: GitOverview | null;
  /** What a running command is doing, such as "Pulling". One command runs at a time. */
  busy: string | null;
  /** A pull found uncommitted changes and waits for the user to say what to do. */
  ask: NonNullable<GitResult['ask']> | null;
  /** A commit failed because git has no name and email. */
  needsIdentity: boolean;
  /** The commit message being written. */
  message: string;
  /** The message goes to the newest commit, not to a new one. */
  amend: boolean;
  setMessage(message: string): void;
  /** Amending puts the newest commit's message in an empty box, and takes it out again. */
  setAmend(amend: boolean): void;
  dismissAsk(): void;
  dismissIdentity(): void;
}

function newestCommit(overview: GitOverview | null): GitCommit | null {
  return (overview?.state === 'ready' && overview.commits[0]) || null;
}

export const useGit = create<GitState>()((set) => ({
  overview: null,
  busy: null,
  ask: null,
  needsIdentity: false,
  message: '',
  amend: false,
  setMessage: (message) => set({ message }),
  setAmend: (amend) =>
    set(({ message, overview }) => {
      const newest = newestCommit(overview);
      const own = newest ? commitMessage(newest) : '';
      if (amend) return { amend, message: message.trim() ? message : own };
      return { amend, message: message === own ? '' : message };
    }),
  dismissAsk: () => set({ ask: null }),
  dismissIdentity: () => set({ needsIdentity: false }),
}));

export function readyOverview(): ReadyOverview | null {
  const view = useGit.getState().overview;
  return view?.state === 'ready' ? view : null;
}

/** Whether the commit being amended is still the newest and can still change. */
function sameToAmend(before: GitOverview | null, after: GitOverview): boolean {
  return (
    after.state === 'ready' &&
    canAmend(after) &&
    newestCommit(before)?.sha === newestCommit(after)?.sha
  );
}

let loading = false;
let again = false;

/** Reads the repository again. Calls while a read runs are folded into one more read. */
export async function refreshGit(): Promise<void> {
  if (loading) {
    again = true;
    return;
  }
  loading = true;
  try {
    do {
      again = false;
      const overview = await invoke('git:overview');
      const before = useGit.getState();
      // Amending ends when the commit was pushed or another one landed on it, from here or
      // from a terminal. The box would otherwise hold a message for the wrong commit.
      if (before.amend && !sameToAmend(before.overview, overview)) before.setAmend(false);
      useGit.setState({ overview });
    } while (again);
  } catch (error) {
    useGit.setState({ overview: { state: 'no-git', message: errorMessage(error) } });
  } finally {
    loading = false;
  }
}

let timer: ReturnType<typeof setTimeout> | null = null;

function refreshSoon(delay = 300): void {
  if (timer) clearTimeout(timer);
  timer = setTimeout(() => {
    timer = null;
    void refreshGit();
  }, delay);
}

/**
 * Runs a git command with `label` shown while it works, then says how it went. A pull
 * that needs an answer about uncommitted changes, or a commit that needs a name and
 * email, leaves its question in the store for the Source Control view to show.
 */
export async function runGit(
  label: string,
  command: () => Promise<GitResult>,
): Promise<GitResult | null> {
  if (useGit.getState().busy) return null;
  useGit.setState({ busy: label });
  try {
    const result = await command();
    if (result.ask) useGit.setState({ ask: result.ask });
    else if (result.needsIdentity) useGit.setState({ needsIdentity: true });
    else notify(result.message, result.ok ? 'info' : 'error');
    return result;
  } catch (error) {
    notify(errorMessage(error), 'error');
    return null;
  } finally {
    useGit.setState({ busy: null });
    void refreshGit();
  }
}

/** Commits with the message in the box, then clears it. */
export async function commitFromBox(): Promise<void> {
  const { message, amend } = useGit.getState();
  const result = await runGit(amend ? 'Amending' : 'Committing', () =>
    invoke('git:commit', message, amend),
  );
  if (result?.ok) useGit.setState({ message: '', amend: false });
}

export async function pullWith(choice: 'stash' | 'commit' | 'amend' | null): Promise<void> {
  useGit.setState({ ask: null });
  const message = useGit.getState().message;
  const result = await runGit('Pulling', () => invoke('git:pull', choice, message));
  if (result?.ok && choice === 'commit') useGit.setState({ message: '' });
}

let started = false;

export function initGit(): void {
  if (started) return;
  started = true;
  subscribe('git:changed', () => refreshSoon(80));
  subscribe('fs:changed', () => refreshSoon(400));
  subscribe('workspace:changed', () => {
    useGit.setState({ ask: null, needsIdentity: false, message: '', amend: false });
    refreshSoon(0);
  });
  void refreshGit();
}
