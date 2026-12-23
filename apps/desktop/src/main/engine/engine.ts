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
import { failedCall, RpcClient } from './rpc-client';
import { loadLoginPath } from '../login-path';
import { killTree } from '../process';

const START_TIMEOUT_MS = 30_000;
const STOP_GRACE_MS = 2_000;

/** Where the engine's Python source lives: next to the app when packaged, in the repo in development. */
function engineSourceDir(): string {
  return app.isPackaged
    ? join(process.resourcesPath, 'engine')
    : join(__dirname, '../../../../python/src');
}

class Engine {
  private child: ChildProcessWithoutNullStreams | null = null;
  private client: RpcClient | null = null;
  private starting: Promise<RpcClient> | null = null;
  private idleTimer: NodeJS.Timeout | null = null;
  /** Kernels the engine reports as running. */
  private readonly kernels = new Set<string>();
  private interpreter: Interpreter | null = null;
  /** The latest interpreter lookup, with the setting and folder it depends on. */
  private lookup: { key: string; result: Promise<Interpreter | null> } | null = null;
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
      return failedCall(error);
    } finally {
      this.scheduleIdle();
    }
  }

  /**
   * Gives a running engine the Hugging Face token that Settings holds now. One that is not
   * running reads it when it starts.
   */
  async updateToken(): Promise<void> {
    const client = this.starting ? await this.starting.catch(() => null) : this.client;
    const token = (await readSecret('huggingface.token')) ?? process.env['HF_TOKEN'] ?? null;
    // The token is saved whatever happens to an engine that is just stopping.
    await client?.call('system.token', { token }).catch(() => undefined);
  }

  private ensureRunning(): Promise<RpcClient> {
    if (this.client) return Promise.resolve(this.client);
    this.starting ??= this.start().finally(() => {
      this.starting = null;
    });
    return this.starting;
  }

  /**
   * The interpreter the engine runs with, found without starting it. The result is kept
   * until the interpreter setting or the open folder changes.
   */
  async resolveInterpreter(): Promise<Interpreter | null> {
    await loadLoginPath();
    const configured = await getSetting('python.interpreter');
    const root = currentWorkspace()?.root ?? null;
    const key = JSON.stringify([configured, root]);
    if (this.lookup?.key !== key) {
      const result = findInterpreter(configured, root).then((found) => {
        // A failed lookup is tried again next time, in case Python was installed since.
        if (!found && this.lookup?.key === key) this.lookup = null;
        return found;
      });
      this.lookup = { key, result };
    }
    return this.lookup.result;
  }

  private async start(): Promise<RpcClient> {
    this.setStatus({ state: 'starting', error: null });
    const configured = await getSetting('python.interpreter');
    const interpreter = await this.resolveInterpreter();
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

    this.kernels.clear();
    const client = new RpcClient(
      (line) => child.stdin.write(line),
      (method, params) => {
        this.trackKernel(method, params);
        broadcast('engine:notification', { method, params });
      },
    );
    child.stdout.setEncoding('utf8');
    child.stdout.on('data', (chunk: string) => client.receive(chunk));
    child.stderr.setEncoding('utf8');
    child.stderr.on('data', (chunk: string) => appendOutput(chunk));
    child.on('error', (error) => appendOutput(`Engine error: ${error.message}`));
    child.on('exit', (code, signal) => {
      if (this.child !== child) return;
      client.failAll('The engine stopped');
      this.kernels.clear();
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

  private trackKernel(method: string, params: unknown): void {
    if (method !== 'notebook.kernel' || !params || typeof params !== 'object') return;
    const { kernel, state } = params as { kernel?: unknown; state?: unknown };
    if (typeof kernel !== 'string') return;
    if (state === 'started') this.kernels.add(kernel);
    if ((state === 'stopped' || state === 'dead') && this.kernels.delete(kernel)) {
      if (this.kernels.size === 0) this.scheduleIdle();
    }
  }

  /** Stops the kernels running now, such as those of a window that reloaded or closed. */
  async shutdownKernels(): Promise<void> {
    const client = this.client;
    if (!client) return;
    const kernels = [...this.kernels];
    await Promise.all(
      kernels.map((kernel) => client.call('notebook.shutdown', { kernel }).catch(() => undefined)),
    );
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
        // A running kernel holds the user's notebook state; stopping would lose it.
        if (this.client && !this.client.busy && this.kernels.size === 0) {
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
