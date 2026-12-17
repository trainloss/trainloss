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

/** The virtual environment an interpreter belongs to, if any. */
export function virtualEnvRoot(
  interpreter: string,
  exists: (path: string) => boolean = existsSync,
): string | null {
  const root = dirname(dirname(interpreter));
  return exists(join(root, 'pyvenv.cfg')) ? root : null;
}
