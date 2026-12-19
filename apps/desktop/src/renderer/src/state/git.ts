import { create } from 'zustand';
import type { GitOverview, GitResult, ReadyOverview } from '@shared/git';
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
  amend: boolean;
  setMessage(message: string): void;
  setAmend(amend: boolean): void;
  dismissAsk(): void;
  dismissIdentity(): void;
}

export const useGit = create<GitState>()((set) => ({
  overview: null,
  busy: null,
  ask: null,
  needsIdentity: false,
  message: '',
  amend: false,
  setMessage: (message) => set({ message }),
  setAmend: (amend) => set({ amend }),
  dismissAsk: () => set({ ask: null }),
  dismissIdentity: () => set({ needsIdentity: false }),
}));

export function readyOverview(): ReadyOverview | null {
  const view = useGit.getState().overview;
  return view?.state === 'ready' ? view : null;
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
