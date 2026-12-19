import { spawn, type ChildProcess } from 'node:child_process';
import type { ContextSize } from '@shared/agent';
import type { ModelChoice, UsageWindow } from '@shared/connections';
import { killTree } from '../process';
import {
  clipOutput,
  type AssistantItem,
  type CompactReport,
  type OneShot,
  type ToolItem,
  type TurnReport,
  type TurnSink,
} from './backend';
import { lineReader, tail, type Program } from './cli';
import type { ToolServer, ToolSession } from './mcp-server';
import type { Tool } from './types';

/**
 * Codex as the agent, through `codex app-server`: the JSON-RPC protocol Codex's own
 * editor integrations use. A turn starts or resumes a thread, and Codex asks TrainLoss
 * before it runs a command or changes a file, so the user approves each one. Sign-in,
 * the account, its models and its plan's usage go through the same server; Codex keeps
 * the sign-in in its home folder and TrainLoss never reads it.
 */

/** Used until Codex reports the model's window. */
export const CODEX_WINDOW = 272_000;

type Json = Record<string, unknown>;

function isObject(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function num(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

const CLIENT = { name: 'trainloss', title: 'TrainLoss', version: '1' };

export class RpcError extends Error {}

/** A JSON-RPC connection to one `codex app-server` process. */
export class CodexServer {
  private next = 1;
  private readonly waiting = new Map<
    number,
    { resolve(value: unknown): void; reject(error: Error): void }
  >();
  private readonly notifications = new Map<string, ((params: Json) => void)[]>();
  private readonly handlers = new Map<string, (params: Json) => Promise<unknown>>();
  private stderr = '';
  private exited: string | null = null;
  readonly closed: Promise<void>;

  constructor(private readonly child: ChildProcess) {
    child.stdout?.on(
      'data',
      lineReader((raw) => {
        let message: unknown;
        try {
          message = JSON.parse(raw);
        } catch {
          return;
        }
        if (isObject(message)) this.receive(message);
      }),
    );
    child.stderr?.on('data', (chunk: Buffer) => {
      this.stderr = (this.stderr + chunk.toString('utf8')).slice(-8000);
    });
    child.stdin?.on('error', () => undefined);
    this.closed = new Promise((resolve) => {
      const end = (reason: string) => {
        this.exited ??= reason;
        for (const entry of this.waiting.values()) entry.reject(new RpcError(this.failure()));
        this.waiting.clear();
        resolve();
      };
      child.on('error', (error) => end(error.message));
      child.on('close', (code) => end(`Codex exited with code ${code}`));
    });
  }

  /** Why the server is gone, in the words its error output used. */
  failure(): string {
    return tail(this.stderr) || this.exited || 'Codex stopped';
  }

  private receive(message: Json): void {
    const id = message['id'];
    const method = message['method'];
    if (typeof id === 'number' && typeof method !== 'string') {
      const entry = this.waiting.get(id);
      if (!entry) return;
      this.waiting.delete(id);
      if (isObject(message['error'])) {
        entry.reject(
          new RpcError(String(message['error']['message'] ?? 'Codex refused the request')),
        );
      } else entry.resolve(message['result']);
      return;
    }
    if (typeof method !== 'string') return;
    const params = isObject(message['params']) ? message['params'] : {};
    if (id !== undefined) {
      // A request from the server, such as an approval.
      const handler = this.handlers.get(method);
      const reply = (body: Json) => this.send({ jsonrpc: '2.0', id, ...body });
      if (!handler) {
        reply({ error: { code: -32601, message: `TrainLoss does not handle ${method}` } });
        return;
      }
      handler(params).then(
        (result) => reply({ result }),
        (error: unknown) =>
          reply({ error: { code: -32000, message: String((error as Error).message) } }),
      );
      return;
    }
    for (const listener of this.notifications.get(method) ?? []) listener(params);
  }

  private send(message: Json): void {
    if (this.child.stdin?.writable) this.child.stdin.write(`${JSON.stringify(message)}\n`);
  }

  request<T = Json>(method: string, params: unknown): Promise<T> {
    if (this.exited) return Promise.reject(new RpcError(this.failure()));
    const id = this.next++;
    return new Promise<T>((resolve, reject) => {
      this.waiting.set(id, { resolve: resolve as (value: unknown) => void, reject });
      this.send({ jsonrpc: '2.0', id, method, params });
    });
  }

  notify(method: string): void {
    this.send({ jsonrpc: '2.0', method });
  }

  on(method: string, listener: (params: Json) => void): void {
    this.notifications.set(method, [...(this.notifications.get(method) ?? []), listener]);
  }

  handle(method: string, handler: (params: Json) => Promise<unknown>): void {
    this.handlers.set(method, handler);
  }

  close(): void {
    this.child.stdin?.end();
    if (this.child.exitCode === null && this.child.pid) {
      const pid = this.child.pid;
      setTimeout(() => {
        if (this.child.exitCode === null) killTree(pid);
      }, 1500).unref();
    }
  }
}

/** Starts `codex app-server` and completes the handshake. */
export async function startCodex(
  program: Program,
  env: NodeJS.ProcessEnv,
  cwd: string,
): Promise<CodexServer> {
  const child = spawn(program.command, [...program.args, 'app-server'], {
    cwd,
    env,
    windowsHide: true,
    stdio: ['pipe', 'pipe', 'pipe'],
    detached: process.platform !== 'win32',
  });
  const server = new CodexServer(child);
  await server.request('initialize', { clientInfo: CLIENT, capabilities: null });
  server.notify('initialized');
  return server;
}

/** Reads a thread's items into conversation items as they start, stream and complete. */
export class CodexItems {
  tokens: number | null = null;
  window: number | null = null;
  private readonly items = new Map<string, AssistantItem | ToolItem>();

  constructor(
    private readonly sink: Pick<TurnSink, 'put'>,
    public model: string,
  ) {}

  /** The tool item for a thread item, made when an approval names one not seen yet. */
  tool(id: string, name: string, subject: string, input: Json): ToolItem {
    const known = this.items.get(id);
    if (known?.kind === 'tool') return known;
    const item: ToolItem = {
      kind: 'tool',
      id: `cx-${id}`,
      name,
      subject,
      input,
      status: 'running',
      output: '',
    };
    this.items.set(id, item);
    return item;
  }

  set(id: string, item: AssistantItem | ToolItem, now = true): void {
    this.items.set(id, item);
    this.sink.put(item, now);
  }

  /** The newest running call to a tool, by its thread item id. */
  runningCall(name: string): string | null {
    let found: string | null = null;
    for (const [id, item] of this.items) {
      if (item.kind === 'tool' && item.name === name && item.status === 'running') found = id;
    }
    return found;
  }

  /** An item/started or item/completed notification. */
  item(raw: unknown, completed: boolean): void {
    if (!isObject(raw) || typeof raw['id'] !== 'string') return;
    const id = raw['id'];
    const type = raw['type'];
    if (type === 'agentMessage') {
      const known = this.items.get(id);
      const text = typeof raw['text'] === 'string' ? raw['text'] : '';
      const base: AssistantItem =
        known?.kind === 'assistant'
          ? known
          : { kind: 'assistant', id: `cx-${id}`, text: '', thinking: '', model: this.model };
      if (completed || !known) this.set(id, { ...base, text: text || base.text });
    } else if (type === 'reasoning') {
      const summary = Array.isArray(raw['summary']) ? raw['summary'].map(String).join('\n\n') : '';
      if (completed && summary) {
        const known = this.items.get(id);
        const base: AssistantItem =
          known?.kind === 'assistant'
            ? known
            : { kind: 'assistant', id: `cx-${id}`, text: '', thinking: '', model: this.model };
        this.set(id, { ...base, thinking: summary });
      }
    } else if (type === 'commandExecution') {
      const command = typeof raw['command'] === 'string' ? raw['command'] : '';
      const item = this.tool(id, 'Shell', command, { command, cwd: raw['cwd'] ?? null });
      const status = raw['status'];
      const output =
        typeof raw['aggregatedOutput'] === 'string'
          ? clipOutput(raw['aggregatedOutput'])
          : item.output;
      this.set(id, {
        ...item,
        status:
          status === 'completed'
            ? 'done'
            : status === 'failed'
              ? 'error'
              : status === 'declined'
                ? 'denied'
                : item.status === 'approval'
                  ? 'approval'
                  : 'running',
        output,
      });
    } else if (type === 'fileChange') {
      const changes = Array.isArray(raw['changes']) ? raw['changes'].filter(isObject) : [];
      const paths = changes.map((change) => String(change['path'] ?? ''));
      const subject =
        paths.length > 1 ? `${paths[0]} and ${paths.length - 1} more` : (paths[0] ?? '');
      const item = this.tool(id, 'Edit', subject, { changes });
      const status = raw['status'];
      this.set(id, {
        ...item,
        input: { changes },
        subject,
        status:
          status === 'completed'
            ? 'done'
            : status === 'failed'
              ? 'error'
              : status === 'declined'
                ? 'denied'
                : item.status === 'approval'
                  ? 'approval'
                  : 'running',
      });
    } else if (type === 'mcpToolCall' || type === 'dynamicToolCall') {
      const tool = String(raw['tool'] ?? 'tool');
      const item = this.tool(id, tool, '', isObject(raw['arguments']) ? raw['arguments'] : {});
      if (completed) {
        const failed = raw['error'] || raw['success'] === false;
        this.set(id, {
          ...item,
          status: item.status === 'denied' ? 'denied' : failed ? 'error' : 'done',
        });
      } else this.set(id, item);
    } else if (type === 'webSearch') {
      const query = typeof raw['query'] === 'string' ? raw['query'] : '';
      const item = this.tool(id, 'Web search', query, { query });
      this.set(id, { ...item, status: completed ? 'done' : 'running' });
    }
  }

  delta(id: unknown, field: 'text' | 'thinking', text: unknown): void {
    if (typeof id !== 'string' || typeof text !== 'string') return;
    const known = this.items.get(id);
    const base: AssistantItem =
      known?.kind === 'assistant'
        ? known
        : { kind: 'assistant', id: `cx-${id}`, text: '', thinking: '', model: this.model };
    this.set(id, { ...base, [field]: base[field] + text }, false);
  }

  usage(params: Json): void {
    const usage = isObject(params['tokenUsage']) ? params['tokenUsage'] : null;
    if (!usage) return;
    const last = isObject(usage['last']) ? usage['last'] : null;
    const tokens = last ? num(last['totalTokens']) : null;
    if (tokens !== null) this.tokens = tokens;
    const window = num(usage['modelContextWindow']);
    if (window) this.window = window;
  }

  context(): ContextSize | null {
    return this.tokens === null
      ? null
      : { tokens: this.tokens, window: this.window ?? CODEX_WINDOW };
  }
}

export interface CodexRunOptions {
  program: Program;
  env: NodeJS.ProcessEnv;
  cwd: string;
  model: string;
  effort: string | null;
  thread: string | null;
  /** Instructions added to Codex's own, such as TrainLoss's and a handoff. */
  instructions: string | null;
  signal: AbortSignal;
  /** TrainLoss's app tools, served for the turn; TrainLoss asks before those that change something. */
  appTools?: ToolServer | null;
}

/** The MCP server name TrainLoss's tools go by in Codex. */
export const CODEX_MCP_SERVER = 'trainloss';

/** Thread settings that add TrainLoss's MCP server for one turn. */
export function appToolConfig(session: ToolSession): Json {
  const prefix = `mcp_servers.${CODEX_MCP_SERVER}`;
  return {
    [`${prefix}.url`]: session.url,
    [`${prefix}.http_headers`]: { Authorization: `Bearer ${session.token}` },
    // TrainLoss asks the user itself, on the call's own item.
    [`${prefix}.default_tools_approval_mode`]: 'approve',
    // Reading a paper downloads it the first time.
    [`${prefix}.tool_timeout_sec`]: 180,
  };
}

/** What a thread runs with: reads are free, every write and command asks first. */
function threadSettings(options: CodexRunOptions, session: ToolSession | null = null): Json {
  return {
    ...(session ? { config: appToolConfig(session) } : {}),
    cwd: options.cwd,
    approvalPolicy: 'on-request',
    sandbox: 'read-only',
    ...(options.model ? { model: options.model } : {}),
    ...(options.instructions ? { developerInstructions: options.instructions } : {}),
  };
}

async function openThread(
  server: CodexServer,
  options: CodexRunOptions,
  session: ToolSession | null,
): Promise<{ id: string; model: string }> {
  if (options.thread) {
    try {
      const resumed = await server.request<Json>('thread/resume', {
        threadId: options.thread,
        excludeTurns: true,
        ...threadSettings(options, session),
      });
      const thread = isObject(resumed['thread']) ? resumed['thread'] : {};
      return {
        id: String(thread['id'] ?? options.thread),
        model: String(resumed['model'] ?? options.model),
      };
    } catch {
      // A thread Codex can no longer find starts over; the conversation carries on.
    }
  }
  const started = await server.request<Json>('thread/start', threadSettings(options, session));
  const thread = isObject(started['thread']) ? started['thread'] : {};
  return { id: String(thread['id'] ?? ''), model: String(started['model'] ?? options.model) };
}

function signedOutError(message: string): boolean {
  return /not logged in|sign in|login|unauthorized|401|token.*(expired|invalid)|authentication/i.test(
    message,
  );
}

/** Runs one turn of a conversation on Codex. */
export async function runCodexTurn(
  options: CodexRunOptions,
  prompt: string,
  sink: TurnSink,
): Promise<TurnReport> {
  let server: CodexServer;
  try {
    server = await startCodex(options.program, options.env, options.cwd);
  } catch (error) {
    return {
      sessionId: options.thread,
      context: null,
      model: options.model,
      error: `Could not start Codex: ${(error as Error).message}`,
    };
  }
  const items = new CodexItems(sink, options.model);
  let threadId = options.thread;
  let turnId: string | null = null;
  let error: string | null = null;

  // An app tool that changes something waits for the user on the call's own item.
  const approveTool = async (tool: Tool, input: Json): Promise<boolean> => {
    const id = items.runningCall(tool.name) ?? `trainloss-${Date.now()}`;
    const item = items.tool(id, tool.name, '', input);
    const waiting: ToolItem = { ...item, status: 'approval' };
    items.set(id, waiting);
    const allow = options.signal.aborted ? false : await sink.approve(waiting);
    items.set(id, { ...waiting, status: allow ? 'running' : 'denied' });
    return allow;
  };
  let session: ToolSession | null = null;
  try {
    session = options.appTools
      ? await options.appTools.open({ approve: approveTool, signal: options.signal })
      : null;
  } catch {
    // The turn goes on with Codex's own tools.
  }

  const approve = async (params: Json, name: string): Promise<boolean> => {
    const itemId = String(params['itemId'] ?? '');
    const command = typeof params['command'] === 'string' ? params['command'] : '';
    const item = items.tool(itemId, name, command, command ? { command } : {});
    const waiting: ToolItem = { ...item, status: 'approval' };
    items.set(itemId, waiting);
    const allow = options.signal.aborted ? false : await sink.approve(waiting);
    items.set(itemId, { ...waiting, status: allow ? 'running' : 'denied' });
    return allow;
  };
  server.handle('item/commandExecution/requestApproval', async (params) => ({
    decision: (await approve(params, 'Shell')) ? 'accept' : 'decline',
  }));
  server.handle('item/fileChange/requestApproval', async (params) => ({
    decision: (await approve(params, 'Edit')) ? 'accept' : 'decline',
  }));
  // Questions back to the user and wider permissions are not part of a TrainLoss turn.
  server.handle('item/permissions/requestApproval', async () => ({ decision: 'decline' }));
  server.handle('item/tool/requestUserInput', async () => {
    throw new Error('TrainLoss cannot answer questions during a turn');
  });

  try {
    const done = new Promise<void>((resolve) => {
      server.on('item/started', (params) => items.item(params['item'], false));
      server.on('item/completed', (params) => items.item(params['item'], true));
      server.on('item/agentMessage/delta', (params) =>
        items.delta(params['itemId'], 'text', params['delta']),
      );
      server.on('item/reasoning/summaryTextDelta', (params) =>
        items.delta(params['itemId'], 'thinking', params['delta']),
      );
      server.on('thread/tokenUsage/updated', (params) => items.usage(params));
      server.on('error', (params) => {
        if (params['willRetry']) return;
        const turnError = isObject(params['error']) ? params['error'] : {};
        error = String(turnError['message'] ?? 'Codex reported an error');
      });
      server.on('turn/completed', (params) => {
        const turn = isObject(params['turn']) ? params['turn'] : {};
        if (turn['status'] === 'failed' && !error) {
          const turnError = isObject(turn['error']) ? turn['error'] : {};
          error = String(turnError['message'] ?? 'The turn failed');
        }
        resolve();
      });
      void server.closed.then(() => {
        error ??= options.signal.aborted ? null : server.failure();
        resolve();
      });
    });
    const thread = await openThread(server, options, session);
    threadId = thread.id;
    items.model = thread.model;
    const onAbort = () => {
      if (threadId && turnId)
        void server.request('turn/interrupt', { threadId, turnId }).catch(() => undefined);
      setTimeout(() => server.close(), 5000).unref();
    };
    options.signal.addEventListener('abort', onAbort, { once: true });
    const started = await server.request<Json>('turn/start', {
      threadId,
      input: [{ type: 'text', text: prompt, text_elements: [] }],
      ...(options.effort ? { effort: options.effort } : {}),
    });
    const turn = isObject(started['turn']) ? started['turn'] : {};
    turnId = typeof turn['id'] === 'string' ? turn['id'] : null;
    await done;
    options.signal.removeEventListener('abort', onAbort);
  } catch (caught) {
    error = (caught as Error).message;
  } finally {
    server.close();
    session?.close();
  }
  const message = options.signal.aborted ? null : error;
  return {
    sessionId: threadId,
    context: items.context(),
    model: items.model,
    error: message,
    signedOut: Boolean(message && signedOutError(message)),
  };
}

/** Compacts a thread in place and reports its size before and after. */
export async function compactCodex(options: CodexRunOptions): Promise<CompactReport> {
  if (!options.thread) return { before: null, after: null, error: 'Nothing to compact yet' };
  let server: CodexServer;
  try {
    server = await startCodex(options.program, options.env, options.cwd);
  } catch (error) {
    return { before: null, after: null, error: (error as Error).message };
  }
  options.signal.addEventListener('abort', () => server.close(), { once: true });
  try {
    let before: number | null = null;
    let after: number | null = null;
    let compacting = false;
    const finished = new Promise<string | null>((resolve) => {
      server.on('thread/tokenUsage/updated', (params) => {
        const usage = isObject(params['tokenUsage']) ? params['tokenUsage'] : {};
        const last = isObject(usage['last']) ? num(usage['last']['totalTokens']) : null;
        if (last === null) return;
        if (compacting) after = last;
        else before = last;
      });
      server.on('turn/started', () => {
        compacting = true;
      });
      server.on('turn/completed', (params) => {
        const turn = isObject(params['turn']) ? params['turn'] : {};
        resolve(
          turn['status'] === 'completed' ? null : 'Codex could not compact this conversation',
        );
      });
      void server.closed.then(() => resolve(server.failure()));
    });
    await server.request('thread/resume', {
      threadId: options.thread,
      excludeTurns: true,
      ...threadSettings(options),
    });
    await server.request('thread/compact/start', { threadId: options.thread });
    const error = await finished;
    return { before, after, error };
  } catch (error) {
    return { before: null, after: null, error: (error as Error).message };
  } finally {
    server.close();
  }
}

/** A single answer on a thread that is not kept, such as a handoff. */
export async function codexOneShot(
  options: Omit<CodexRunOptions, 'thread' | 'instructions'>,
  prompt: string,
  timeoutMs = 180_000,
): Promise<OneShot> {
  let server: CodexServer;
  try {
    server = await startCodex(options.program, options.env, options.cwd);
  } catch (error) {
    return { text: '', error: (error as Error).message };
  }
  const timer = setTimeout(() => server.close(), timeoutMs);
  const onAbort = () => server.close();
  options.signal.addEventListener('abort', onAbort, { once: true });
  try {
    let text = '';
    let failed: string | null = null;
    const done = new Promise<void>((resolve) => {
      server.on('item/completed', (params) => {
        const item = isObject(params['item']) ? params['item'] : {};
        if (item['type'] === 'agentMessage' && typeof item['text'] === 'string')
          text = item['text'];
      });
      server.on('turn/completed', (params) => {
        const turn = isObject(params['turn']) ? params['turn'] : {};
        if (turn['status'] !== 'completed') failed = 'The model did not finish';
        resolve();
      });
      void server.closed.then(() => {
        failed ??= server.failure();
        resolve();
      });
    });
    const started = await server.request<Json>('thread/start', {
      cwd: options.cwd,
      approvalPolicy: 'never',
      sandbox: 'read-only',
      ephemeral: true,
      ...(options.model ? { model: options.model } : {}),
    });
    const thread = isObject(started['thread']) ? started['thread'] : {};
    await server.request('turn/start', {
      threadId: thread['id'],
      input: [{ type: 'text', text: prompt, text_elements: [] }],
      effort: 'low',
    });
    await done;
    if (options.signal.aborted) return { text: '', error: 'Stopped' };
    return failed ? { text: '', error: failed } : { text, error: null };
  } catch (error) {
    return { text: '', error: options.signal.aborted ? 'Stopped' : (error as Error).message };
  } finally {
    clearTimeout(timer);
    options.signal.removeEventListener('abort', onAbort);
    server.close();
  }
}

export interface CodexAccount {
  signedIn: boolean;
  account: string | null;
}

const PLAN_NAMES: Record<string, string> = {
  free: 'Free',
  go: 'Go',
  plus: 'Plus',
  pro: 'Pro',
  team: 'Team',
  business: 'Business',
  enterprise: 'Enterprise',
  edu: 'Edu',
};

export async function codexAccount(server: CodexServer): Promise<CodexAccount> {
  const read = await server.request<Json>('account/read', {});
  const account = isObject(read['account']) ? read['account'] : null;
  if (!account) return { signedIn: false, account: null };
  if (account['type'] === 'apiKey') return { signedIn: true, account: 'API key' };
  const email = typeof account['email'] === 'string' ? account['email'] : null;
  const plan =
    typeof account['planType'] === 'string'
      ? (PLAN_NAMES[account['planType']] ?? account['planType'])
      : null;
  return { signedIn: true, account: [email, plan].filter(Boolean).join(' · ') || null };
}

export async function codexModels(server: CodexServer): Promise<ModelChoice[]> {
  const list = await server.request<Json>('model/list', {});
  const data = Array.isArray(list['data']) ? list['data'].filter(isObject) : [];
  return data
    .filter((model) => !model['hidden'])
    .map((model) => ({
      id: String(model['model'] ?? model['id'] ?? ''),
      name: String(model['displayName'] ?? model['id'] ?? ''),
      ...(typeof model['description'] === 'string' ? { description: model['description'] } : {}),
      ...(Array.isArray(model['supportedReasoningEfforts'])
        ? {
            efforts: model['supportedReasoningEfforts']
              .filter(isObject)
              .map((entry) => String(entry['reasoningEffort'] ?? ''))
              .filter(Boolean),
          }
        : {}),
    }))
    .filter((model) => model.id);
}

function windowLabel(minutes: number | null, fallback: string): string {
  if (!minutes) return fallback;
  if (minutes % 10080 === 0) return minutes === 10080 ? 'Weekly' : `${minutes / 10080} weeks`;
  if (minutes % 1440 === 0) return `${minutes / 1440} days`;
  if (minutes % 60 === 0) return `${minutes / 60} hours`;
  return `${minutes} minutes`;
}

/** The plan's usage limits, as Codex reports them. */
export async function codexUsage(server: CodexServer): Promise<UsageWindow[]> {
  const read = await server.request<Json>('account/rateLimits/read', {});
  const limits = isObject(read['rateLimits']) ? read['rateLimits'] : {};
  const windows: UsageWindow[] = [];
  for (const [key, fallback] of [
    ['primary', 'Short window'],
    ['secondary', 'Long window'],
  ] as const) {
    const window = isObject(limits[key]) ? limits[key] : null;
    const used = window ? num(window['usedPercent']) : null;
    if (!window || used === null) continue;
    const resets = num(window['resetsAt']);
    windows.push({
      label: windowLabel(num(window['windowDurationMins']), fallback),
      usedPercent: used,
      resetsAt: resets ? new Date(resets * 1000).toISOString() : null,
    });
  }
  return windows;
}

/** Starts a ChatGPT sign-in. Codex serves the page's redirect itself and reports the end. */
export async function codexLogin(
  server: CodexServer,
): Promise<{ url: string; done: Promise<{ ok: boolean; error: string | null }> }> {
  let loginId: string | null = null;
  const done = new Promise<{ ok: boolean; error: string | null }>((resolve) => {
    server.on('account/login/completed', (params) => {
      if (loginId && params['loginId'] && params['loginId'] !== loginId) return;
      resolve({
        ok: params['success'] === true,
        error: typeof params['error'] === 'string' ? params['error'] : null,
      });
    });
    void server.closed.then(() => resolve({ ok: false, error: 'The sign-in was stopped' }));
  });
  const started = await server.request<Json>('account/login/start', { type: 'chatgpt' });
  loginId = typeof started['loginId'] === 'string' ? started['loginId'] : null;
  const url = typeof started['authUrl'] === 'string' ? started['authUrl'] : '';
  if (!url) throw new RpcError('Codex did not give a sign-in page');
  return { url, done };
}
