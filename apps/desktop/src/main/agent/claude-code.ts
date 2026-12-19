import { spawn, type ChildProcess } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import type { ContextSize } from '@shared/agent';
import type { ModelChoice } from '@shared/connections';
import { killTree } from '../process';
import {
  clipOutput,
  resultText,
  subjectOf,
  type AssistantItem,
  type CompactReport,
  type OneShot,
  type ToolItem,
  type TurnReport,
  type TurnSink,
} from './backend';
import { lineReader, runProgram, tail, type Program } from './cli';
import type { ToolServer } from './mcp-server';

/**
 * Claude Code as the agent: a turn runs `claude -p` with stream-json on both pipes. The
 * prompt goes in on stdin, every event comes out on stdout, and each tool call that needs
 * permission comes out as a control request that TrainLoss answers after asking the user,
 * the same way Claude Code asks in its own terminal. TrainLoss never handles the sign-in's
 * tokens: Claude Code keeps them in its config folder.
 */

/** Used when the stream reports no window. A smaller one only starts new conversations
 *  sooner, never overfills one. */
export const CLAUDE_WINDOW = 200_000;

type Json = Record<string, unknown>;

function isObject(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function num(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/** The conversation's size after one model call: what went in and what came out. */
export function usageSize(usage: unknown): number | null {
  if (!isObject(usage)) return null;
  const parts = [
    'input_tokens',
    'cache_read_input_tokens',
    'cache_creation_input_tokens',
    'output_tokens',
  ]
    .map((key) => num(usage[key]))
    .filter((value): value is number => value !== null);
  return parts.length ? parts.reduce((sum, value) => sum + value, 0) : null;
}

/**
 * The window the result line reports (modelUsage[<model id>].contextWindow). The entry
 * for the requested model wins; otherwise the largest one, since helper models such as
 * Haiku ride the same map with smaller windows.
 */
export function windowOf(modelUsage: unknown, model: string): number | null {
  if (!isObject(modelUsage)) return null;
  let best: number | null = null;
  for (const [key, entry] of Object.entries(modelUsage)) {
    const window = isObject(entry) ? num(entry['contextWindow']) : null;
    if (!window || window <= 0) continue;
    if (model && key.startsWith(model)) return window;
    if (best === null || window > best) best = window;
  }
  return best;
}

const SIGNED_OUT =
  /not logged in|please run \/login|run `?claude (auth )?login|invalid api key|oauth token (has )?expired|authentication_error|credit balance is too low/i;

/** A request from the CLI for permission to run a tool. */
export interface PermissionRequest {
  requestId: string;
  toolName: string;
  toolUseId: string | null;
  input: Json;
}

/**
 * Reads one turn's stream-json lines into conversation items. Claude Code writes each
 * content block of a message as its own line, after streaming it with
 * --include-partial-messages, so text is keyed by message and set from the final blocks.
 * Lines from subagents (with a parent tool call) are not shown; their permission
 * requests still are.
 */
export class ClaudeStream {
  sessionId: string | null = null;
  model: string;
  /** Size after the latest top-level model call. */
  tokens: number | null = null;
  window: number | null = null;
  done = false;
  error: string | null = null;
  signedOut = false;
  /** The result text, for a run with no tools such as a handoff. */
  resultText = '';
  compacted: { before: number | null; after: number | null } | null = null;

  private readonly messages = new Map<
    string,
    { item: AssistantItem; text: string[]; thinking: string[] }
  >();
  private readonly tools = new Map<string, ToolItem>();
  private readonly denied = new Set<string>();
  private streaming: string | null = null;

  constructor(
    private readonly sink: Pick<TurnSink, 'put'>,
    model: string,
  ) {
    this.model = model;
  }

  private message(id: string): { item: AssistantItem; text: string[]; thinking: string[] } {
    let entry = this.messages.get(id);
    if (!entry) {
      entry = {
        item: { kind: 'assistant', id: `cc-${id}`, text: '', thinking: '', model: this.model },
        text: [],
        thinking: [],
      };
      this.messages.set(id, entry);
    }
    return entry;
  }

  /** The tool item for a call, made when a permission request names a call not seen yet. */
  tool(id: string, name: string, input: Json): ToolItem {
    let item = this.tools.get(id);
    if (!item) {
      item = {
        kind: 'tool',
        id: `cc-tool-${id}`,
        name,
        subject: subjectOf(input),
        input,
        status: 'running',
        output: '',
      };
      this.tools.set(id, item);
    }
    return item;
  }

  setTool(id: string, item: ToolItem): void {
    this.tools.set(id, item);
  }

  markDenied(toolUseId: string): void {
    this.denied.add(toolUseId);
  }

  /** Reads one line. Returns a permission request when the line is one. */
  feed(line: unknown): PermissionRequest | null {
    if (!isObject(line)) return null;
    const type = line['type'];
    if (typeof line['session_id'] === 'string' && line['session_id']) {
      this.sessionId = line['session_id'];
    }
    const topLevel = !line['parent_tool_use_id'];

    if (type === 'system') {
      if (line['subtype'] === 'init' && typeof line['model'] === 'string')
        this.model = line['model'];
      if (line['subtype'] === 'compact_boundary') {
        const meta = isObject(line['compact_metadata']) ? line['compact_metadata'] : {};
        this.compacted = { before: num(meta['pre_tokens']), after: num(meta['post_tokens']) };
      }
      return null;
    }

    if (type === 'stream_event' && topLevel && isObject(line['event'])) {
      const event = line['event'];
      if (event['type'] === 'message_start' && isObject(event['message'])) {
        const id = event['message']['id'];
        if (typeof id === 'string') this.streaming = id;
      } else if (
        event['type'] === 'content_block_delta' &&
        this.streaming &&
        isObject(event['delta'])
      ) {
        const delta = event['delta'];
        const entry = this.message(this.streaming);
        if (delta['type'] === 'text_delta' && typeof delta['text'] === 'string') {
          entry.item = { ...entry.item, text: entry.item.text + delta['text'] };
          this.sink.put(entry.item, false);
        } else if (delta['type'] === 'thinking_delta' && typeof delta['thinking'] === 'string') {
          entry.item = { ...entry.item, thinking: entry.item.thinking + delta['thinking'] };
          this.sink.put(entry.item, false);
        }
      }
      return null;
    }

    if (type === 'assistant' && isObject(line['message'])) {
      const message = line['message'];
      if (typeof message['model'] === 'string' && topLevel) this.model = message['model'];
      if (!topLevel) return null;
      const size = usageSize(message['usage']);
      if (size !== null) this.tokens = size;
      const id = typeof message['id'] === 'string' ? message['id'] : randomUUID();
      const entry = this.message(id);
      const content = Array.isArray(message['content']) ? message['content'] : [];
      // Text is shown before the calls that follow it in the message.
      const showText = () => {
        const text = entry.text.join('');
        const thinking = entry.thinking.join('\n\n');
        entry.item = {
          ...entry.item,
          model: this.model,
          text: text || entry.item.text,
          thinking: thinking || entry.item.thinking,
        };
        this.sink.put(entry.item);
      };
      for (const block of content) {
        if (!isObject(block)) continue;
        if (block['type'] === 'text' && typeof block['text'] === 'string') {
          entry.text.push(block['text']);
          showText();
        } else if (block['type'] === 'thinking' && typeof block['thinking'] === 'string') {
          entry.thinking.push(block['thinking']);
          showText();
        } else if (block['type'] === 'tool_use' && typeof block['id'] === 'string') {
          const input = isObject(block['input']) ? block['input'] : {};
          const name = typeof block['name'] === 'string' ? block['name'] : 'tool';
          const known = this.tools.get(block['id']);
          const item: ToolItem = known
            ? { ...known, name, input, subject: subjectOf(input) }
            : this.tool(block['id'], name, input);
          this.tools.set(block['id'], item);
          this.sink.put(item);
        }
      }
      return null;
    }

    if (type === 'user' && isObject(line['message']) && topLevel) {
      const content = line['message']['content'];
      if (!Array.isArray(content)) return null;
      for (const block of content) {
        if (!isObject(block) || block['type'] !== 'tool_result') continue;
        const id = block['tool_use_id'];
        if (typeof id !== 'string') continue;
        const item = this.tools.get(id);
        if (!item) continue;
        const output = clipOutput(resultText(block['content']));
        const status = this.denied.has(id) ? 'denied' : block['is_error'] ? 'error' : 'done';
        const next: ToolItem = { ...item, status, output };
        this.tools.set(id, next);
        this.sink.put(next);
      }
      return null;
    }

    if (type === 'control_request' && isObject(line['request'])) {
      const request = line['request'];
      if (request['subtype'] !== 'can_use_tool') return null;
      return {
        requestId: String(line['request_id'] ?? ''),
        toolName: typeof request['tool_name'] === 'string' ? request['tool_name'] : 'tool',
        toolUseId: typeof request['tool_use_id'] === 'string' ? request['tool_use_id'] : null,
        input: isObject(request['input']) ? request['input'] : {},
      };
    }

    if (type === 'result') {
      this.done = true;
      const window = windowOf(line['modelUsage'], this.model);
      if (window) this.window = window;
      const text = typeof line['result'] === 'string' ? line['result'] : '';
      this.resultText = text;
      if (
        line['is_error'] ||
        (typeof line['subtype'] === 'string' && line['subtype'] !== 'success')
      ) {
        this.error = text || describeSubtype(String(line['subtype'] ?? 'error'));
        if (SIGNED_OUT.test(this.error)) this.signedOut = true;
      }
    }
    return null;
  }

  context(): ContextSize | null {
    return this.tokens === null
      ? null
      : { tokens: this.tokens, window: this.window ?? CLAUDE_WINDOW };
  }
}

function describeSubtype(subtype: string): string {
  if (subtype === 'error_max_turns') return 'Claude Code reached its turn limit';
  if (subtype === 'error_max_budget_usd') return 'Claude Code reached its spending limit';
  return 'Claude Code stopped with an error';
}

/** One user message in stream-json form. */
export function userLine(text: string): string {
  return `${JSON.stringify({
    type: 'user',
    message: { role: 'user', content: [{ type: 'text', text }] },
    parent_tool_use_id: null,
  })}\n`;
}

export function permissionResponse(requestId: string, allow: boolean, input: Json): string {
  const response = allow
    ? { behavior: 'allow', updatedInput: input }
    : { behavior: 'deny', message: 'The user denied this call. Ask what they want instead.' };
  return `${JSON.stringify({
    type: 'control_response',
    response: { subtype: 'success', request_id: requestId, response },
  })}\n`;
}

function interruptLine(): string {
  return `${JSON.stringify({
    type: 'control_request',
    request_id: `trainloss-${randomUUID()}`,
    request: { subtype: 'interrupt' },
  })}\n`;
}

export interface ClaudeRunOptions {
  program: Program;
  env: NodeJS.ProcessEnv;
  cwd: string;
  /** Model or alias; "default" lets Claude Code choose. */
  model: string;
  effort: string | null;
  resume: string | null;
  /** A file with text appended to Claude Code's own system prompt. */
  systemFile: string | null;
  signal: AbortSignal;
  /**
   * TrainLoss's app tools, served for the turn. Claude Code asks TrainLoss before the
   * ones that change something, like its own tools; the others run without asking.
   */
  appTools?: { server: ToolServer; readOnly: string[] } | null;
}

/** The MCP server name TrainLoss's tools go by in Claude Code. */
export const CLAUDE_MCP_SERVER = 'trainloss';

/** The flags that give a turn TrainLoss's app tools through its MCP server. */
export function appToolArgs(url: string, token: string, readOnly: string[]): string[] {
  const config = {
    mcpServers: {
      [CLAUDE_MCP_SERVER]: { type: 'http', url, headers: { Authorization: `Bearer ${token}` } },
    },
  };
  return [
    '--mcp-config',
    JSON.stringify(config),
    '--allowedTools',
    readOnly.map((name) => `mcp__${CLAUDE_MCP_SERVER}__${name}`).join(','),
  ];
}

function runArgs(options: ClaudeRunOptions, extra: string[] = []): string[] {
  return [
    '-p',
    '--input-format',
    'stream-json',
    '--output-format',
    'stream-json',
    '--verbose',
    '--include-partial-messages',
    '--permission-mode',
    'default',
    '--permission-prompt-tool',
    'stdio',
    ...(options.model && options.model !== 'default' ? ['--model', options.model] : []),
    ...(options.effort ? ['--effort', options.effort] : []),
    ...(options.resume ? ['--resume', options.resume] : []),
    ...(options.systemFile ? ['--append-system-prompt-file', options.systemFile] : []),
    ...extra,
  ];
}

function start(options: ClaudeRunOptions, args: string[]): ChildProcess {
  return spawn(options.program.command, [...options.program.args, ...args], {
    cwd: options.cwd,
    env: options.env,
    windowsHide: true,
    stdio: ['pipe', 'pipe', 'pipe'],
    detached: process.platform !== 'win32',
  });
}

/** Ends a run: asks it to stop, then makes sure it is gone. */
function stop(child: ChildProcess, write: (line: string) => void): void {
  write(interruptLine());
  setTimeout(() => {
    if (child.exitCode === null && child.pid) killTree(child.pid);
  }, 4000).unref();
}

/** Runs one turn of a conversation on Claude Code. */
export async function runClaudeTurn(
  options: ClaudeRunOptions,
  prompt: string,
  sink: TurnSink,
): Promise<TurnReport> {
  let session: Awaited<ReturnType<ToolServer['open']>> | null = null;
  try {
    session = options.appTools
      ? await options.appTools.server.open({ approve: null, signal: options.signal })
      : null;
  } catch {
    // The turn goes on with Claude Code's own tools.
  }
  const extra =
    session && options.appTools
      ? appToolArgs(session.url, session.token, options.appTools.readOnly)
      : [];
  try {
    return await runClaude(options, prompt, sink, extra);
  } finally {
    session?.close();
  }
}

function runClaude(
  options: ClaudeRunOptions,
  prompt: string,
  sink: TurnSink,
  extra: string[],
): Promise<TurnReport> {
  return new Promise((resolve) => {
    const stream = new ClaudeStream(sink, options.model);
    let stderr = '';
    let settled = false;
    const child = start(options, runArgs(options, extra));
    const write = (line: string) => {
      if (child.stdin?.writable) child.stdin.write(line);
    };

    const finish = (error: string | null) => {
      if (settled) return;
      settled = true;
      options.signal.removeEventListener('abort', onAbort);
      child.stdin?.end();
      resolve({
        sessionId: stream.sessionId ?? options.resume,
        context: stream.context(),
        model: stream.model,
        error: options.signal.aborted ? null : error,
        signedOut: stream.signedOut,
      });
    };
    const onAbort = () => stop(child, write);
    options.signal.addEventListener('abort', onAbort);

    child.stdout?.on(
      'data',
      lineReader((raw) => {
        let line: unknown;
        try {
          line = JSON.parse(raw);
        } catch {
          return;
        }
        if (isObject(line) && line['type'] === 'control_request') {
          const request = stream.feed(line);
          if (request) void answer(request);
          else if (isObject(line['request']) && line['request']['subtype'] !== 'can_use_tool') {
            // Requests TrainLoss does not take part in, such as hooks it never set up.
            write(
              `${JSON.stringify({
                type: 'control_response',
                response: {
                  subtype: 'error',
                  request_id: line['request_id'],
                  error: 'Not supported',
                },
              })}\n`,
            );
          }
          return;
        }
        stream.feed(line);
        // The turn is over: closing stdin lets the CLI exit.
        if (stream.done) child.stdin?.end();
      }),
    );
    child.stderr?.on('data', (chunk: Buffer) => {
      stderr = (stderr + chunk.toString('utf8')).slice(-8000);
    });
    child.stdin?.on('error', () => undefined);
    child.on('error', (error) => finish(`Could not start Claude Code: ${error.message}`));
    child.on('close', (code) => {
      if (stream.done) finish(stream.error);
      else
        finish(
          options.signal.aborted ? null : tail(stderr) || `Claude Code exited with code ${code}`,
        );
    });

    async function answer(request: PermissionRequest) {
      const id = request.toolUseId ?? request.requestId;
      const waiting: ToolItem = {
        ...stream.tool(id, request.toolName, request.input),
        status: 'approval',
      };
      stream.setTool(id, waiting);
      // Shown for the user to allow or deny before the answer is awaited.
      sink.put(waiting);
      const allow = options.signal.aborted ? false : await sink.approve(waiting);
      if (!allow) stream.markDenied(id);
      stream.setTool(id, { ...waiting, status: allow ? 'running' : 'denied' });
      sink.put({ ...waiting, status: allow ? 'running' : 'denied' });
      write(permissionResponse(request.requestId, allow, request.input));
    }

    write(userLine(prompt));
  });
}

/**
 * Compacts a session in place: Claude Code summarizes its own transcript, keeps the
 * session id, and reports the size before and after.
 */
export function compactClaude(options: ClaudeRunOptions): Promise<CompactReport> {
  return new Promise((resolve) => {
    const stream = new ClaudeStream({ put: () => undefined }, options.model);
    let stderr = '';
    const child = start(options, runArgs(options));
    options.signal.addEventListener(
      'abort',
      () => {
        if (child.exitCode === null && child.pid) killTree(child.pid);
      },
      { once: true },
    );
    child.stdout?.on(
      'data',
      lineReader((raw) => {
        try {
          stream.feed(JSON.parse(raw));
        } catch {
          return;
        }
        if (stream.done) child.stdin?.end();
      }),
    );
    child.stderr?.on('data', (chunk: Buffer) => {
      stderr = (stderr + chunk.toString('utf8')).slice(-8000);
    });
    child.stdin?.on('error', () => undefined);
    child.on('error', (error) => resolve({ before: null, after: null, error: error.message }));
    child.on('close', (code) => {
      if (stream.compacted && !stream.error) {
        resolve({ ...stream.compacted, error: null });
      } else {
        resolve({
          before: null,
          after: null,
          error: stream.error ?? (tail(stderr) || `Claude Code exited with code ${code}`),
        });
      }
    });
    child.stdin?.write(userLine('/compact'));
  });
}

/** A single answer with no tools and no saved session, such as a handoff. */
export function claudeOneShot(
  options: Omit<ClaudeRunOptions, 'resume' | 'systemFile'>,
  prompt: string,
  timeoutMs = 180_000,
): Promise<OneShot> {
  return new Promise((resolve) => {
    const stream = new ClaudeStream({ put: () => undefined }, options.model);
    let stderr = '';
    let text = '';
    const child = start({ ...options, resume: null, systemFile: null }, [
      '-p',
      '--input-format',
      'stream-json',
      '--output-format',
      'stream-json',
      '--verbose',
      '--tools',
      '',
      '--no-session-persistence',
      ...(options.model && options.model !== 'default' ? ['--model', options.model] : []),
      ...(options.effort ? ['--effort', options.effort] : []),
    ]);
    const end = () => {
      if (child.exitCode === null && child.pid) killTree(child.pid);
    };
    const timer = setTimeout(end, timeoutMs);
    options.signal.addEventListener('abort', end, { once: true });
    child.stdout?.on(
      'data',
      lineReader((raw) => {
        try {
          stream.feed(JSON.parse(raw));
        } catch {
          return;
        }
        if (stream.done) {
          text = stream.resultText;
          child.stdin?.end();
        }
      }),
    );
    child.stderr?.on('data', (chunk: Buffer) => {
      stderr = (stderr + chunk.toString('utf8')).slice(-8000);
    });
    child.stdin?.on('error', () => undefined);
    child.on('error', (error) => {
      clearTimeout(timer);
      options.signal.removeEventListener('abort', end);
      resolve({ text: '', error: error.message });
    });
    child.on('close', (code) => {
      clearTimeout(timer);
      options.signal.removeEventListener('abort', end);
      if (options.signal.aborted) resolve({ text: '', error: 'Stopped' });
      else if (stream.done && !stream.error) resolve({ text, error: null });
      else
        resolve({
          text: '',
          error: stream.error ?? (tail(stderr) || `Claude Code exited with code ${code}`),
        });
    });
    child.stdin?.write(userLine(prompt));
  });
}

export interface ClaudeAccount {
  signedIn: boolean;
  account: string | null;
}

/** Who Claude Code is signed in as, from `claude auth status`. */
export async function claudeStatus(
  program: Program,
  env: NodeJS.ProcessEnv,
): Promise<ClaudeAccount> {
  const result = await runProgram(program, ['auth', 'status', '--json'], { env, timeout: 30_000 });
  try {
    const status = JSON.parse(result.out) as Json;
    const signedIn = status['loggedIn'] === true;
    const email = [status['email'], status['emailAddress'], status['account']].find(
      (value): value is string => typeof value === 'string' && value.includes('@'),
    );
    const plan = [status['subscriptionType'], status['plan'], status['orgName']].find(
      (value): value is string => typeof value === 'string' && value.trim() !== '',
    );
    const account = [email, plan ? planName(plan) : null].filter(Boolean).join(' · ') || null;
    return { signedIn, account: signedIn ? account : null };
  } catch {
    return { signedIn: false, account: null };
  }
}

function planName(plan: string): string {
  const known: Record<string, string> = {
    max: 'Max',
    pro: 'Pro',
    team: 'Team',
    enterprise: 'Enterprise',
  };
  return known[plan.toLowerCase()] ?? plan;
}

/** The models the signed-in account offers, from the CLI's own handshake. Starting
 *  Claude Code this way makes no model call. */
export function claudeModels(
  program: Program,
  env: NodeJS.ProcessEnv,
  cwd: string,
): Promise<ModelChoice[]> {
  return new Promise((resolve) => {
    const child = spawn(
      program.command,
      [
        ...program.args,
        '-p',
        '--input-format',
        'stream-json',
        '--output-format',
        'stream-json',
        '--verbose',
      ],
      {
        cwd,
        env,
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'ignore'],
        detached: process.platform !== 'win32',
      },
    );
    let models: ModelChoice[] = [];
    const end = () => {
      clearTimeout(timer);
      child.stdin?.end();
      if (child.exitCode === null && child.pid) killTree(child.pid);
      resolve(models);
    };
    const timer = setTimeout(end, 20_000);
    child.stdout?.on(
      'data',
      lineReader((raw) => {
        let line: unknown;
        try {
          line = JSON.parse(raw);
        } catch {
          return;
        }
        if (!isObject(line) || line['type'] !== 'control_response') return;
        const response = isObject(line['response']) ? line['response']['response'] : null;
        const list =
          isObject(response) && Array.isArray(response['models']) ? response['models'] : [];
        models = list.filter(isObject).map((entry) => ({
          id: String(entry['value'] ?? ''),
          name: String(entry['displayName'] ?? entry['value'] ?? ''),
          ...(typeof entry['description'] === 'string'
            ? { description: entry['description'] }
            : {}),
          ...(Array.isArray(entry['supportedEffortLevels'])
            ? { efforts: entry['supportedEffortLevels'].map(String) }
            : {}),
        }));
        models = models.filter((model) => model.id);
        end();
      }),
    );
    child.stdin?.on('error', () => undefined);
    child.on('error', end);
    child.stdin?.write(
      `${JSON.stringify({ type: 'control_request', request_id: 'trainloss-models', request: { subtype: 'initialize' } })}\n`,
    );
  });
}
