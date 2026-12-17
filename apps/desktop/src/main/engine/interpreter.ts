import { execFile } from 'node:child_process';
import { access } from 'node:fs/promises';
import { join } from 'node:path';
import { promisify } from 'node:util';

const run = promisify(execFile);
const MIN_VERSION: [number, number] = [3, 10];

export interface Interpreter {
  path: string;
  version: string;
}

const PROBE =
  'import json, sys; print(json.dumps({"path": sys.executable, "version": "%d.%d.%d" % sys.version_info[:3]}))';

/** Runs the interpreter once to read its real path and version. */
export async function probe(command: string, args: string[] = []): Promise<Interpreter | null> {
  try {
    const { stdout } = await run(command, [...args, '-c', PROBE], {
      timeout: 15_000,
      windowsHide: true,
    });
    const info = JSON.parse(stdout.trim().split(/\r?\n/).pop() ?? '') as Interpreter;
    const [major = 0, minor = 0] = info.version.split('.').map(Number);
    const [needMajor, needMinor] = MIN_VERSION;
    if (major < needMajor || (major === needMajor && minor < needMinor)) return null;
    return info;
  } catch {
    return null;
  }
}

async function exists(path: string): Promise<boolean> {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

/** Interpreters of virtual environments a project folder commonly holds. */
export function venvPythons(root: string): string[] {
  const names = ['.venv', 'venv', 'env'];
  return names.map((name) =>
    process.platform === 'win32'
      ? join(root, name, 'Scripts', 'python.exe')
      : join(root, name, 'bin', 'python'),
  );
}

/**
 * Picks an interpreter in this order: the path from Settings, a virtual environment in
 * the open folder, then the Python on PATH.
 */
export async function findInterpreter(
  configured: string,
  workspaceRoot: string | null,
): Promise<Interpreter | null> {
  if (configured.trim()) return probe(configured.trim());

  if (workspaceRoot) {
    for (const candidate of venvPythons(workspaceRoot)) {
      if (await exists(candidate)) {
        const found = await probe(candidate);
        if (found) return found;
      }
    }
  }

  const onPath: [string, string[]][] =
    process.platform === 'win32'
      ? [
          ['py', ['-3']],
          ['python', []],
        ]
      : [
          ['python3', []],
          ['python', []],
        ];
  for (const [command, args] of onPath) {
    const found = await probe(command, args);
    if (found) return found;
  }
  return null;
}

export const MINIMUM_PYTHON = MIN_VERSION.join('.');
