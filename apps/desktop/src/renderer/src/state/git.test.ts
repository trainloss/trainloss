import type { GitCommit, ReadyOverview } from '@shared/git';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { refreshGit, useGit } from './git';

const answers = vi.hoisted(() => ({ overview: null as unknown }));
vi.mock('../lib/bridge', () => ({
  invoke: async () => answers.overview,
  subscribe: () => () => undefined,
  errorMessage: (error: unknown) => String(error),
}));

function commit(sha: string, subject: string, more: Partial<GitCommit> = {}): GitCommit {
  return {
    sha,
    shortSha: sha.slice(0, 7),
    subject,
    body: '',
    author: 'Ada',
    date: '2026-12-22T10:00:00Z',
    merge: false,
    pushed: false,
    ...more,
  };
}

function overview(...commits: GitCommit[]): ReadyOverview {
  return {
    state: 'ready',
    root: '/work',
    branch: 'main',
    head: null,
    unborn: false,
    upstream: 'origin/main',
    remotes: ['origin'],
    ahead: 1,
    behind: 0,
    staged: [],
    unstaged: [],
    conflicted: [],
    commits,
    more: false,
    branches: ['main'],
    remoteBranches: [],
    stopped: null,
    identity: { name: 'Ada', email: 'ada@example.com' },
  };
}

const newest = commit('bbb', 'Raise the rate', { body: 'The loss was flat.' });
const amending = () => {
  const { amend, message } = useGit.getState();
  return { amend, message };
};

beforeEach(() => useGit.setState({ overview: overview(newest), message: '', amend: false }));

describe('amending the newest commit', () => {
  it('fills an empty box with the whole message, and empties it again', () => {
    useGit.getState().setAmend(true);
    expect(amending()).toEqual({ amend: true, message: 'Raise the rate\n\nThe loss was flat.' });
    useGit.getState().setAmend(false);
    expect(amending()).toEqual({ amend: false, message: '' });
  });

  it('keeps what the user wrote', () => {
    useGit.getState().setMessage('Mine');
    useGit.getState().setAmend(true);
    expect(amending().message).toBe('Mine');
    useGit.getState().setAmend(false);
    expect(amending().message).toBe('Mine');
  });

  it('goes on while the commit stays the newest', async () => {
    useGit.getState().setAmend(true);
    answers.overview = overview(newest);
    await refreshGit();
    expect(amending().amend).toBe(true);
  });

  it('ends once the commit is pushed or another one follows it', async () => {
    for (const after of [
      overview({ ...newest, pushed: true }),
      overview(commit('ccc', 'From the terminal'), newest),
    ]) {
      useGit.setState({ overview: overview(newest), message: '', amend: false });
      useGit.getState().setAmend(true);
      answers.overview = after;
      await refreshGit();
      expect(amending()).toEqual({ amend: false, message: '' });
    }
  });
});
