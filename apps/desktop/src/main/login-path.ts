import { spawn } from 'node:child_process';
import { killTree } from './process';

const MARK = '_TRAINLOSS_ENV_';

// printf and env work the same in sh, bash, zsh and fish, and env prints PATH joined with
// colons in each of them.
const SCRIPT = `printf '${MARK}'; /usr/bin/env; printf '${MARK}'`;

/** The PATH line of `env` output between the markers, which profile scripts may surround. */
export function pathFromEnvOutput(output: string): string | null {
  const start = output.indexOf(MARK);
  const end = output.lastIndexOf(MARK);
  if (start === -1 || end <= start) return null;
  const line = output
    .slice(start + MARK.length, end)
    .split('\n')
    .find((entry) => entry.startsWith('PATH='));
  const value = line?.slice('PATH='.length).trim();
  return value ? value : null;
}

/** The login shell's folders first, then any others from the current PATH. */
export function mergePaths(login: string, current: string | undefined): string {
  const folders = [...login.split(':'), ...(current ?? '').split(':')].filter(Boolean);
  return [...new Set(folders)].join(':');
}

/**
 * PATH as the user's interactive login shell sets it, or null if the shell fails or takes
 * longer than `timeout` milliseconds. The shell's input is closed, so a profile that asks a
 * question gets no answer instead of waiting.
 */
export function loginShellPath(shell: string, timeout = 10_000): Promise<string | null> {
  return new Promise((resolve) => {
    let output = '';
    let done = false;
    const finish = (value: string | null) => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      resolve(value);
    };
    const child = spawn(shell, ['-ilc', SCRIPT], {
      stdio: ['ignore', 'pipe', 'ignore'],
      detached: true,
    });
    const timer = setTimeout(() => {
      if (child.pid) killTree(child.pid);
      finish(null);
    }, timeout);
    child.stdout.on('data', (chunk: Buffer) => (output += chunk.toString()));
    child.on('error', () => finish(null));
    child.on('close', () => finish(pathFromEnvOutput(output)));
  });
}

let loaded: Promise<void> | null = null;

/**
 * Apps opened from the macOS Finder or a Linux desktop launcher start with the PATH of the
 * desktop session, which lacks the folders that Homebrew, pyenv, conda and the python.org
 * installer add in shell profiles. When TrainLoss was not started from a terminal, this reads
 * PATH from the user's login shell once, so the engine finds the Python the terminal finds.
 */
export function loadLoginPath(): Promise<void> {
  loaded ??= (async () => {
    if (process.platform === 'win32' || process.env['TERM']) return;
    const shell = process.env['SHELL'] || (process.platform === 'darwin' ? '/bin/zsh' : '/bin/sh');
    const path = await loginShellPath(shell);
    if (path) process.env['PATH'] = mergePaths(path, process.env['PATH']);
  })();
  return loaded;
}
