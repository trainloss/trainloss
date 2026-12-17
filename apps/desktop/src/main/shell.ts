import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';

/** The shell a new terminal runs: the configured one, or the platform's default. */
export function shellCommand(
  configured: string,
  platform: NodeJS.Platform = process.platform,
  env: NodeJS.ProcessEnv = process.env,
): { file: string; args: string[] } {
  if (configured) return { file: configured, args: [] };
  if (platform === 'win32') return { file: 'powershell.exe', args: ['-NoLogo'] };
  if (platform === 'darwin') return { file: env['SHELL'] || '/bin/zsh', args: ['-l'] };
  return { file: env['SHELL'] || '/bin/bash', args: [] };
}

/**
 * The folders that put a Python interpreter's `python` and its scripts, such as `pip`,
 * first on PATH. A virtual environment keeps both in one folder.
 */
export function pythonFolders(
  interpreter: string,
  platform: NodeJS.Platform = process.platform,
  exists: (path: string) => boolean = existsSync,
): string[] {
  const folder = dirname(interpreter);
  const scripts = join(folder, 'Scripts');
  return platform === 'win32' && exists(scripts) ? [folder, scripts] : [folder];
}

/**
 * How to run one command line in a shell and exit: the program and its arguments, or for
 * cmd, a command line for Node to pass through `cmd /d /s /c`.
 */
export function commandInvocation(
  shell: { file: string; args: string[] },
  command: string,
  platform: NodeJS.Platform = process.platform,
): { file: string; args: string[] } | { cmd: string; line: string } {
  const name = shell.file
    .split(/[\\/]/)
    .pop()!
    .toLowerCase()
    .replace(/\.exe$/, '');
  if (name === 'cmd') return { cmd: shell.file, line: command };
  if (name === 'powershell' || name === 'pwsh') {
    return {
      file: shell.file,
      args: ['-NoLogo', '-NoProfile', '-NonInteractive', '-Command', command],
    };
  }
  // A login shell on macOS reads the profile that sets PATH; apps opened from the Finder
  // start without it.
  return { file: shell.file, args: [platform === 'darwin' ? '-lc' : '-c', command] };
}

/** The virtual environment an interpreter belongs to, if any. */
export function virtualEnvRoot(
  interpreter: string,
  exists: (path: string) => boolean = existsSync,
): string | null {
  const root = dirname(dirname(interpreter));
  return exists(join(root, 'pyvenv.cfg')) ? root : null;
}
