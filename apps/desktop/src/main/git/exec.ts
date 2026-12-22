import { spawn } from 'node:child_process';
import { killTree } from '../process';

export interface GitOutput {
  /** The exit code; -1 when git could not be started. */
  code: number;
  out: string;
  err: string;
}

/** Local commands answer fast; this only stops a stuck one. */
const LOCAL_TIMEOUT_MS = 60_000;
/** Fetch and push may wait on a credential helper's sign-in window. */
export const NETWORK_TIMEOUT_MS = 5 * 60_000;
/** Output beyond this is dropped, so a huge diff cannot exhaust memory. */
const MAX_OUTPUT = 32 * 1024 * 1024;

export interface GitOptions {
  timeout?: number;
  /** Extra environment, on top of the app's. */
  env?: NodeJS.ProcessEnv;
  /** Written to git's standard input. */
  input?: string;
}

/**
 * Runs git and collects its output. Git never waits on a terminal prompt: one that
 * needs a password it has no helper for fails with its own message instead.
 */
export function git(cwd: string, args: string[], options: GitOptions = {}): Promise<GitOutput> {
  return new Promise((resolve) => {
    let out = '';
    let err = '';
    let settled = false;
    const finish = (result: GitOutput) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(result);
    };
    const env: NodeJS.ProcessEnv = {
      ...process.env,
      GIT_TERMINAL_PROMPT: '0',
      ...options.env,
    };
    // An SSH key with a passphrase or an unknown host would wait on a prompt nobody
    // sees; batch mode makes ssh fail instead. A command the user set stays theirs.
    if (!env['GIT_SSH_COMMAND'] && !env['GIT_SSH']) {
      env['GIT_SSH_COMMAND'] = 'ssh -o BatchMode=yes';
    }
    let child;
    try {
      child = spawn('git', args, {
        cwd,
        env,
        windowsHide: true,
        stdio: [options.input === undefined ? 'ignore' : 'pipe', 'pipe', 'pipe'],
        detached: process.platform !== 'win32',
      });
    } catch (error) {
      resolve({ code: -1, out: '', err: (error as Error).message });
      return;
    }
    const timer = setTimeout(() => {
      if (child.pid) killTree(child.pid);
      finish({ code: -1, out, err: `${err}\ngit took too long and was stopped`.trim() });
    }, options.timeout ?? LOCAL_TIMEOUT_MS);
    child.stdout?.setEncoding('utf8');
    child.stderr?.setEncoding('utf8');
    child.stdout?.on('data', (chunk: string) => {
      if (out.length < MAX_OUTPUT) out += chunk;
    });
    child.stderr?.on('data', (chunk: string) => {
      if (err.length < 64 * 1024) err += chunk;
    });
    child.on('error', (error) => finish({ code: -1, out, err: error.message }));
    child.on('close', (code) => finish({ code: code ?? -1, out, err }));
    if (options.input !== undefined) {
      child.stdin?.on('error', () => undefined);
      child.stdin?.end(options.input);
    }
  });
}

/**
 * The line of git's output that says what went wrong, without its "fatal:" prefix. Warnings,
 * such as one about line endings for every file, can come before it.
 */
export function firstLine(text: string): string {
  const lines = text
    .split(/\r?\n/)
    .map((entry) => entry.trim())
    .filter((entry) => entry && !entry.startsWith('hint:'));
  const line =
    lines.find((entry) => /^(fatal|error):/i.test(entry)) ??
    lines.find((entry) => !/^warning:/i.test(entry)) ??
    lines[0] ??
    '';
  return line.replace(/^(fatal|error|warning):\s*/i, '');
}

/** Whether the run failed because git itself is missing. */
export function gitMissing(result: GitOutput): boolean {
  return result.code === -1 && /ENOENT|not found|cannot find/i.test(result.err);
}
