import { existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { basename } from 'node:path';
import { spawn, type IPty } from '@lydell/node-pty';
import { broadcast } from './broadcast';
import { engine } from './engine/engine';
import { venvPythons } from './engine/interpreter';
import { getSetting } from './settings';
import { pythonFolders, shellCommand, virtualEnvRoot } from './shell';
import { currentWorkspace } from './workspace';

/** Output is sent in batches, at most this often, so a chatty program does not flood IPC. */
const FLUSH_MS = 8;
const MAX_TERMINALS = 10;

interface Session {
  pty: IPty;
  buffer: string;
  timer: NodeJS.Timeout | null;
  killed: boolean;
}

const sessions = new Map<number, Session>();
const exitWaiters = new Set<() => void>();
let lastId = 0;

/**
 * The Python a terminal puts first on PATH: the one in Settings, the engine's, or a
 * virtual environment in the open folder. Without one, PATH is left as it is.
 */
async function terminalPython(): Promise<string | null> {
  const configured = (await getSetting('python.interpreter')).trim();
  if (configured) return configured;
  const running = engine.interpreterPath();
  if (running) return running;
  const root = currentWorkspace()?.root;
  return root ? (venvPythons(root).find((candidate) => existsSync(candidate)) ?? null) : null;
}

async function terminalEnv(): Promise<Record<string, string>> {
  const env: Record<string, string> = {};
  for (const [key, value] of Object.entries(process.env)) {
    if (value !== undefined) env[key] = value;
  }
  // Set for this app's own processes; programs in the terminal should not see them.
  delete env['ELECTRON_RENDERER_URL'];
  delete env['ELECTRON_RUN_AS_NODE'];
  env['TERM_PROGRAM'] = 'TrainLoss';
  env['COLORTERM'] = 'truecolor';

  const interpreter = await terminalPython();
  if (interpreter) {
    const pathKey = Object.keys(env).find((key) => key.toUpperCase() === 'PATH') ?? 'PATH';
    const separator = process.platform === 'win32' ? ';' : ':';
    env[pathKey] = [...pythonFolders(interpreter), env[pathKey] ?? ''].join(separator);
    const venv = virtualEnvRoot(interpreter);
    if (venv) env['VIRTUAL_ENV'] = venv;
  }
  return env;
}

function flush(id: number): void {
  const session = sessions.get(id);
  if (!session) return;
  if (session.timer) clearTimeout(session.timer);
  session.timer = null;
  if (!session.buffer) return;
  const data = session.buffer;
  session.buffer = '';
  broadcast('terminal:data', { id, data });
}

function size(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0 && value <= 2000
    ? value
    : fallback;
}

export async function createTerminal(
  cols: unknown,
  rows: unknown,
): Promise<{ id: number; shell: string }> {
  if (sessions.size >= MAX_TERMINALS) throw new Error(`Close a terminal to open another`);
  const { file, args } = shellCommand(await getSetting('terminal.shell'));
  const cwd = currentWorkspace()?.root ?? homedir();
  const pty = spawn(file, args, {
    name: 'xterm-256color',
    cols: size(cols, 80),
    rows: size(rows, 24),
    cwd,
    env: await terminalEnv(),
  });
  lastId += 1;
  const id = lastId;
  const session: Session = { pty, buffer: '', timer: null, killed: false };
  sessions.set(id, session);
  pty.onData((data) => {
    session.buffer += data;
    session.timer ??= setTimeout(() => flush(id), FLUSH_MS);
  });
  pty.onExit(({ exitCode }) => {
    flush(id);
    sessions.delete(id);
    broadcast('terminal:exit', { id, exitCode });
    if (sessions.size === 0) {
      for (const resolve of exitWaiters) resolve();
      exitWaiters.clear();
    }
  });
  return { id, shell: basename(file).replace(/\.exe$/i, '') };
}

export function writeTerminal(id: unknown, data: unknown): void {
  if (typeof id !== 'number' || typeof data !== 'string') return;
  sessions.get(id)?.pty.write(data);
}

export function resizeTerminal(id: unknown, cols: unknown, rows: unknown): void {
  if (typeof id !== 'number') return;
  const session = sessions.get(id);
  if (!session) return;
  try {
    session.pty.resize(size(cols, 80), size(rows, 24));
  } catch {
    // The process may have exited between the check and the resize.
  }
}

function kill(session: Session): void {
  // On Windows a kill starts a helper process; a second kill would start another.
  if (session.killed) return;
  session.killed = true;
  session.pty.kill();
}

export function killTerminal(id: unknown): void {
  if (typeof id !== 'number') return;
  const session = sessions.get(id);
  if (session) kill(session);
}

export function killAllTerminals(): void {
  for (const session of sessions.values()) kill(session);
}

export function hasTerminals(): boolean {
  return sessions.size > 0;
}

/** Resolves once every terminal has exited, or after `timeoutMs`. */
export function allTerminalsExited(timeoutMs: number): Promise<void> {
  if (sessions.size === 0) return Promise.resolve();
  return new Promise((resolve) => {
    const done = () => {
      clearTimeout(timer);
      exitWaiters.delete(done);
      resolve();
    };
    const timer = setTimeout(done, timeoutMs);
    exitWaiters.add(done);
  });
}
