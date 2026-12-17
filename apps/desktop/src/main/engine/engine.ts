import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { delimiter, join } from 'node:path';
import { app } from 'electron';
import type { EngineCallResult, EngineStatus } from '@shared/engine';
import { broadcast } from '../broadcast';
import { appendOutput } from '../output';
import { readSecret } from '../secrets';
import { getSetting } from '../settings';
import { currentWorkspace } from '../workspace';
import { findInterpreter, MINIMUM_PYTHON, type Interpreter } from './interpreter';
import { RpcClient, RpcError } from './rpc-client';

const START_TIMEOUT_MS = 30_000;
const STOP_GRACE_MS = 2_000;

/** Where the engine's Python source lives: next to the app when packaged, in the repo in development. */
function engineSourceDir(): string {
  return app.isPackaged
    ? join(process.resourcesPath, 'engine')
    : join(__dirname, '../../../../python/src');
}

function killTree(pid: number): void {
  if (process.platform === 'win32') {
    spawn('taskkill', ['/pid', String(pid), '/T', '/F'], { windowsHide: true });
  } else {
    try {
      process.kill(pid, 'SIGKILL');
    } catch {
      // Already gone.
    }
  }
}

class Engine {
  private child: ChildProcessWithoutNullStreams | null = null;
  private client: RpcClient | null = null;
  private starting: Promise<RpcClient> | null = null;
  private idleTimer: NodeJS.Timeout | null = null;
  private interpreter: Interpreter | null = null;
  status: EngineStatus = { state: 'stopped', interpreter: null, pythonVersion: null, error: null };

  private setStatus(change: Partial<EngineStatus>): void {
    this.status = { ...this.status, ...change };
    broadcast('engine:status', this.status);
  }

  async call(method: string, params: Record<string, unknown>): Promise<EngineCallResult> {
    try {
      const client = await this.ensureRunning();
      this.clearIdle();
      const value = await client.call(method, params);
      return { ok: true, value };
    } catch (error) {
      if (error instanceof RpcError) return { ok: false, code: error.code, message: error.message };
      return { ok: false, code: -32000, message: (error as Error).message };
    } finally {
      this.scheduleIdle();
    }
  }

  private ensureRunning(): Promise<RpcClient> {
    if (this.client) return Promise.resolve(this.client);
    this.starting ??= this.start().finally(() => {
      this.starting = null;
    });
    return this.starting;
  }

  private async start(): Promise<RpcClient> {
    this.setStatus({ state: 'starting', error: null });
    const configured = await getSetting('python.interpreter');
    const interpreter = await findInterpreter(configured, currentWorkspace()?.root ?? null);
    if (!interpreter) {
      const message = configured
        ? `The interpreter in Settings did not run as Python ${MINIMUM_PYTHON} or newer`
        : `No Python ${MINIMUM_PYTHON} or newer was found`;
      this.setStatus({ state: 'error', error: message, interpreter: null, pythonVersion: null });
      throw new Error(message);
    }
    this.interpreter = interpreter;

    const env: NodeJS.ProcessEnv = {
      ...process.env,
      PYTHONPATH: [engineSourceDir(), process.env['PYTHONPATH']].filter(Boolean).join(delimiter),
      PYTHONSAFEPATH: '1',
      PYTHONUNBUFFERED: '1',
      PYTHONIOENCODING: 'utf-8',
    };
    const token = await readSecret('huggingface.token');
    if (token) env['HF_TOKEN'] = token;

    appendOutput(`Starting the engine with ${interpreter.path}`);
    const child = spawn(interpreter.path, ['-m', 'trainloss_engine'], {
      cwd: engineSourceDir(),
      env,
      windowsHide: true,
    });
    this.child = child;

    const client = new RpcClient(
      (line) => child.stdin.write(line),
      (method, params) => broadcast('engine:notification', { method, params }),
    );
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => client.receive(chunk));
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (chunk: string) => appendOutput(chunk));
    child.on('error', (error) => appendOutput(`Engine error: ${error.message}`));
    child.on('exit', (code, signal) => {
      if (this.child !== child) return;
      client.failAll('The engine stopped');
      this.child = null;
      this.client = null;
      this.clearIdle();
      const expected = this.status.state === 'stopped';
      if (!expected) appendOutput(`The engine exited (${signal ?? `code ${code}`})`);
      this.setStatus(
        expected || code === 0
          ? { state: 'stopped' }
          : { state: 'error', error: `The engine exited with ${signal ?? `code ${code}`}` },
      );
    });

    try {
      await client.call('system.ping', {}, START_TIMEOUT_MS);
    } catch (error) {
      this.stop();
      this.setStatus({ state: 'error', error: (error as Error).message });
      throw error;
    }
    this.client = client;
    this.setStatus({
      state: 'running',
      interpreter: interpreter.path,
      pythonVersion: interpreter.version,
      error: null,
    });
    return client;
  }

  private clearIdle(): void {
    if (this.idleTimer) clearTimeout(this.idleTimer);
    this.idleTimer = null;
  }

  private scheduleIdle(): void {
    this.clearIdle();
    void getSetting('python.engineIdleMinutes').then((minutes) => {
      this.clearIdle();
      this.idleTimer = setTimeout(() => {
        if (this.client && !this.client.busy) {
          appendOutput('Stopping the idle engine');
          this.stop();
        }
      }, minutes * 60_000);
    });
  }

  /** Closes standard input so the engine can exit cleanly, then kills it if it lingers. */
  stop(): void {
    this.clearIdle();
    const child = this.child;
    if (!child) return;
    this.setStatus({ state: 'stopped' });
    child.stdin.end();
    const timer = setTimeout(() => {
      if (child.exitCode === null && child.pid) killTree(child.pid);
    }, STOP_GRACE_MS);
    child.once('exit', () => clearTimeout(timer));
  }

  async restart(): Promise<EngineStatus> {
    this.stop();
    await new Promise((resolve) => setTimeout(resolve, 200));
    await this.ensureRunning().catch(() => undefined);
    this.scheduleIdle();
    return this.status;
  }

  interpreterPath(): string | null {
    return this.interpreter?.path ?? null;
  }
}

export const engine = new Engine();
