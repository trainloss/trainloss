import { spawn } from '@lydell/node-pty';
import type { Program } from './cli';

/** Drops terminal escape codes, so what a CLI printed can be read as text. */
export function plainText(text: string): string {
  return (
    text
      // eslint-disable-next-line no-control-regex
      .replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, '')
      // eslint-disable-next-line no-control-regex
      .replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, '')
      // eslint-disable-next-line no-control-regex
      .replace(/\x1b[@-Z\\-_]/g, '')
      .replace(/\r\n?/g, '\n')
  );
}

/** Web addresses in a CLI's output, in the order they appeared. */
export function urlsIn(text: string): string[] {
  return [...plainText(text).matchAll(/https:\/\/[^\s"'<>]+/g)].map((match) =>
    match[0].replace(/[).,;]+$/, ''),
  );
}

export interface PtyRun {
  write(text: string): void;
  kill(): void;
  /** Resolves with the exit code. */
  exit: Promise<number>;
}

/**
 * Runs a CLI in a pseudo-terminal, for commands such as a sign-in that only work when
 * they think a person is at a terminal. The terminal is wide, so long links stay on one
 * line.
 */
export function runInPty(
  program: Program,
  args: string[],
  options: { env: NodeJS.ProcessEnv; cwd: string; onData(text: string): void },
): PtyRun {
  const pty = spawn(program.command, [...program.args, ...args], {
    name: 'xterm-256color',
    cols: 400,
    rows: 40,
    cwd: options.cwd,
    env: options.env as Record<string, string>,
  });
  const exit = new Promise<number>((resolve) => {
    pty.onExit(({ exitCode }) => resolve(exitCode));
  });
  pty.onData((data) => options.onData(data));
  return {
    write: (text) => pty.write(text),
    kill: () => {
      try {
        pty.kill();
      } catch {
        // Already gone.
      }
    },
    exit,
  };
}
