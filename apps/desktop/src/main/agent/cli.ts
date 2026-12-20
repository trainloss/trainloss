import { execFile } from 'node:child_process';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { delimiter, extname, join, win32 } from 'node:path';
import { loadLoginPath } from '../login-path';

/** How to start a program: the executable and the arguments that come before its own. */
export interface Program {
  command: string;
  args: string[];
  /** Where it was found, for messages. */
  path: string;
}

function isFile(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

function onPath(name: string): string | null {
  const folders = (process.env['PATH'] ?? '').split(delimiter).filter(Boolean);
  const extensions =
    process.platform === 'win32'
      ? ['.exe', '.cmd', '.bat', ...(process.env['PATHEXT'] ?? '').toLowerCase().split(';')]
      : [''];
  for (const folder of folders) {
    for (const extension of [...new Set(extensions)]) {
      const candidate = join(folder, name + extension);
      if (isFile(candidate)) return candidate;
    }
  }
  return null;
}

/**
 * npm installs a CLI on Windows as a .cmd file that only cmd.exe can run. Running the
 * program it points at instead keeps every argument intact: cmd.exe would mangle quotes
 * and line breaks. The shim's paths are Windows paths on any system. Returns null when the
 * file is not a shim this can read.
 */
export function readShim(path: string, text: string): Program | null {
  const folder = win32.dirname(path);
  const targets = [...text.matchAll(/"%dp0%\\([^"]+)"/gi)].map((match) => match[1]!);
  const target = targets.find((entry) => !/(^|\\)node(\.exe)?$/i.test(entry));
  if (!target) return null;
  const full = win32.join(folder, target);
  const extension = win32.extname(full).toLowerCase();
  if (extension === '.exe') return { command: full, args: [], path };
  if (['.js', '.cjs', '.mjs'].includes(extension)) {
    const local = win32.join(folder, 'node.exe');
    const node = existsSync(local) ? local : (onPath('node') ?? 'node');
    return { command: node, args: [full], path };
  }
  return null;
}

const found = new Map<string, Program | null>();

/** Finds a CLI such as claude or codex the way a terminal would. */
export async function findProgram(name: string): Promise<Program | null> {
  if (found.has(name)) return found.get(name)!;
  await loadLoginPath();
  const path = onPath(name);
  let program: Program | null = null;
  if (path) {
    const extension = extname(path).toLowerCase();
    if (process.platform === 'win32' && (extension === '.cmd' || extension === '.bat')) {
      try {
        program = readShim(path, readFileSync(path, 'utf8'));
      } catch {
        program = null;
      }
    } else {
      program = { command: path, args: [], path };
    }
  }
  found.set(name, program);
  return program;
}

/** Looks for the CLI again, after the person installed it. */
export function forgetProgram(name: string): void {
  found.delete(name);
}

/** Runs a program to completion and returns its output. */
export function runProgram(
  program: Program,
  args: string[],
  options: { env?: NodeJS.ProcessEnv; cwd?: string; timeout?: number } = {},
): Promise<{ code: number; out: string; err: string }> {
  return new Promise((resolve) => {
    execFile(
      program.command,
      [...program.args, ...args],
      {
        env: options.env ?? process.env,
        cwd: options.cwd,
        timeout: options.timeout ?? 30_000,
        windowsHide: true,
        maxBuffer: 8 * 1024 * 1024,
      },
      (error, out, err) => {
        const code =
          error && typeof (error as NodeJS.ErrnoException & { code?: unknown }).code === 'number'
            ? Number((error as { code: number }).code)
            : error
              ? -1
              : 0;
        resolve({
          code,
          out: String(out),
          err: String(err || (error && !out ? error.message : '')),
        });
      },
    );
  });
}

/** The environment a CLI runs in: the app's, without settings that would sign it in some
 *  other way than the connection says. */
export function cliEnv(overrides: Record<string, string | undefined>): NodeJS.ProcessEnv {
  const env: NodeJS.ProcessEnv = { ...process.env };
  for (const [key, value] of Object.entries(overrides)) {
    if (value === undefined) delete env[key];
    else env[key] = value;
  }
  // Electron sets this for its own child processes; a CLI must run as itself.
  delete env['ELECTRON_RUN_AS_NODE'];
  return env;
}

/** Splits a stream into lines and hands each complete one over. */
export function lineReader(onLine: (line: string) => void): (chunk: Buffer | string) => void {
  let buffer = '';
  return (chunk) => {
    buffer += typeof chunk === 'string' ? chunk : chunk.toString('utf8');
    const parts = buffer.split('\n');
    buffer = parts.pop() ?? '';
    for (const part of parts) {
      const line = part.trim();
      if (line) onLine(line);
    }
  };
}

/** The last lines of a stream's error output, short enough for one message. */
export function tail(text: string): string {
  return text
    .trim()
    .split(/\r?\n/)
    .filter((line) => line.trim() && !/^WARNING: proceeding, even though/.test(line))
    .slice(-2)
    .join(' ')
    .slice(0, 400);
}
