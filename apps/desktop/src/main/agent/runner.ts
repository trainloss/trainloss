import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { app } from 'electron';
import type { AgentContext, AgentItem, ContextSize } from '@shared/agent';
import { connectionModel, SERVICES, type Connection } from '@shared/connections';
import { messagePreface } from './preface';
import { getSetting } from '../settings';
import { apiOneShot, runApiTurn } from './api-turn';
import type { CompactReport, OneShot, TurnOutcome, TurnSink } from './backend';
import { CLAUDE_WINDOW, claudeOneShot, compactClaude, runClaudeTurn } from './claude-code';
import { codexOneShot, compactCodex, runCodexTurn } from './codex';
import {
  cliFor,
  connectionModels,
  getConnection,
  keyFor,
  listedWindow,
  markSignedOut,
} from './connections';
import type { ConversationRecord } from './conversations';
import { appToolServer, readOnlyAppTools } from './app-server';
import { APP_TOOLS, APP_TOOLS_GUIDE } from './app-tools';
import { CARRY_HEADING, digestEntries, digestOf } from './handoff';
import { TOOLS } from './tools';
import type { Provider } from './types';

/**
 * Runs a conversation's turns on whatever its connection is: an API through TrainLoss's
 * own tool loop, or Claude Code or Codex through their CLIs. A conversation can move
 * between connections; the one it moves to gets what it has not seen yet, so the
 * conversation carries on.
 */

const PLATFORM_NAMES: Partial<Record<NodeJS.Platform, string>> = {
  win32: 'Windows',
  darwin: 'macOS',
  linux: 'Linux',
};

/** TrainLoss's instructions for its own tool loop, the same on every turn so providers
 *  can cache them. */
export function systemPrompt(root: string | null, platform: NodeJS.Platform): string {
  return [
    'You are the agent in TrainLoss, a workbench for machine learning workloads: training code, notebooks, training runs and views of the models they produce.',
    root
      ? `The user's project folder is ${root}. Paths you pass to tools are relative to it, and tools cannot reach files outside it.`
      : 'No project folder is open, so file and command tools will fail. Ask the user to open a folder if the task needs one.',
    `The computer runs ${PLATFORM_NAMES[platform] ?? platform}.`,
    'Read files before changing them, and change only what the task needs. Use edit_file for changes to existing files.',
    'run_command is for short commands such as installing a package, running tests or checking a version. Do not start training runs with it; give the user the command to run in the terminal instead.',
    'The user approves every file change and command before it runs. If they deny one, ask what they want instead of trying the same call again.',
    'When the user asks about a model, a dataset or a training run in the project, inspect it with the tools rather than guessing.',
    APP_TOOLS_GUIDE,
    'Write in plain, short sentences. Use Markdown for code and lists.',
  ].join('\n\n');
}

/** What Claude Code and Codex get on top of their own instructions. */
export function cliPrompt(root: string | null): string {
  return [
    'You are working inside TrainLoss, a workbench for machine learning workloads: training code, notebooks, training runs and views of the models they produce.',
    root
      ? `The user's project folder is ${root}.`
      : 'No project folder is open in TrainLoss. Ask the user to open one if the task needs files.',
    'Do not start training runs or other long jobs yourself; give the user the command to run in the TrainLoss terminal instead.',
    'The user approves file changes and commands in TrainLoss. If they deny one, ask what they want instead of trying the same call again.',
    `TrainLoss's own tools come from its MCP server, named trainloss. ${APP_TOOLS_GUIDE}`,
  ].join('\n\n');
}

/** The system text with the conversation's standing text after it. */
function withStanding(base: string, standing: string | null): string {
  return standing ? `${base}\n\n${standing}` : base;
}

/** Windows TrainLoss assumes when a service reports none: conservative, so Auto hands off
 *  early rather than overfilling. */
function fallbackWindow(connection: Connection, model: string): number | null {
  if (connection.contextWindow) return connection.contextWindow;
  const listed = listedWindow(connection.id, model);
  if (listed) return listed;
  if (connection.service === 'anthropic' || connection.service === 'claude-code')
    return CLAUDE_WINDOW;
  return null;
}

export class RunSetupError extends Error {}

/** The conversation's connection, or the default one when it has none or it was removed. */
export async function connectionOf(record: ConversationRecord): Promise<Connection> {
  const connection = (await getConnection(record.connectionId)) ?? (await getConnection(null));
  if (!connection) throw new RunSetupError('Add a connection in Settings to use the agent');
  const info = SERVICES[connection.service];
  if (connection.status === 'missing-cli') {
    throw new RunSetupError(`${info.cli?.name ?? info.name} is not installed on this computer`);
  }
  if (connection.status === 'signing-in') {
    throw new RunSetupError(`${connection.label} is still signing in`);
  }
  if (connection.status === 'signed-out') {
    if (info.kind === 'subscription')
      throw new RunSetupError(`Sign in to ${connection.label} in Settings`);
    if (info.kind === 'api-key') throw new RunSetupError(`No API key for ${connection.label}`);
    throw new RunSetupError(`No base URL set for ${connection.label}`);
  }
  return connection;
}

let describeAnthropic: ((error: unknown) => string | null) | null = null;
let describeOpenAI: ((error: unknown, provider: string) => string | null) | null = null;

function describeError(error: unknown): string | null {
  return describeAnthropic?.(error) ?? describeOpenAI?.(error, 'The provider') ?? null;
}

async function apiProvider(connection: Connection, model: string): Promise<Provider> {
  const key = await keyFor(connection);
  const effort = await getSetting('agent.effort');
  if (connection.service === 'anthropic') {
    if (!key) throw new RunSetupError(`No API key for ${connection.label}`);
    const module = await import('./anthropic');
    describeAnthropic ??= module.anthropicError;
    return module.anthropicProvider({ apiKey: key, model, baseUrl: '', effort });
  }
  const module = await import('./openai');
  describeOpenAI ??= module.openAIError;
  if (!model) throw new RunSetupError(`Choose a model for ${connection.label}`);
  if (!key && connection.service !== 'endpoint')
    throw new RunSetupError(`No API key for ${connection.label}`);
  const baseUrl =
    connection.service === 'google'
      ? module.GOOGLE_OPENAI_BASE_URL
      : connection.service === 'endpoint'
        ? connection.baseUrl
        : '';
  return module.openAIProvider({
    // Servers on this computer often need no key; the client still sends a header.
    apiKey: key ?? 'none',
    model,
    baseUrl,
    // OpenAI and Google report usage when asked; other servers may refuse the field.
    usage: connection.service !== 'endpoint',
  });
}

/** An empty folder for CLI runs with no project open, so they never work in the home folder. */
async function cliFolder(root: string | null): Promise<string> {
  if (root) return root;
  const folder = join(app.getPath('userData'), 'agent', 'no-folder');
  await mkdir(folder, { recursive: true });
  return folder;
}

/** The file Claude Code reads the conversation's system text from. Written once: the text
 *  is frozen for the conversation. */
async function systemFile(record: ConversationRecord, text: string): Promise<string> {
  const folder = join(app.getPath('userData'), 'agent', 'prompts');
  const path = join(folder, `${record.id}.md`);
  try {
    if ((await readFile(path, 'utf8')) === text) return path;
  } catch {
    // Not written yet.
  }
  await mkdir(folder, { recursive: true });
  await writeFile(path, text, 'utf8');
  return path;
}

/** Messages a model taking over has not seen, as a block ahead of the user's message. */
export function carriedBlock(items: AgentItem[]): string | null {
  const entries = digestEntries(items);
  if (!entries.length) return null;
  return `${CARRY_HEADING}\n${digestOf(entries)}\n\nThe user's new message:`;
}

const CLAUDE_EFFORTS = new Set(['low', 'medium', 'high', 'xhigh', 'max']);

async function codexEffort(connection: Connection, model: string): Promise<string | null> {
  const wanted = await getSetting('agent.effort');
  const effort = wanted === 'max' ? 'xhigh' : wanted;
  const list = await connectionModels(connection.id).catch(() => []);
  const entry = list.find((candidate) => candidate.id === model) ?? list[0];
  return entry?.efforts?.includes(effort) ? effort : null;
}

/**
 * Runs one message on the conversation. `items` are the conversation's items before the
 * message; the caller adds the message and everything the turn produces.
 */
export async function runTurn(
  record: ConversationRecord,
  items: AgentItem[],
  text: string,
  context: AgentContext,
  root: string | null,
  sink: TurnSink,
  signal: AbortSignal,
): Promise<TurnOutcome> {
  let connection: Connection;
  try {
    connection = await connectionOf(record);
  } catch (error) {
    return {
      connectionId: record.connectionId ?? '',
      api: false,
      model: record.model,
      context: null,
      error: (error as Error).message,
      setup: true,
    };
  }
  const model = record.model || connectionModel(connection);
  const preface = messagePreface(context);
  const api = SERVICES[connection.service].kind !== 'subscription';
  const base = { connectionId: connection.id, model, api };

  if (api) {
    let provider: Provider;
    try {
      provider = await apiProvider(connection, model);
    } catch (error) {
      return {
        ...base,
        context: null,
        error: (error as Error).message,
        setup: error instanceof RunSetupError,
      };
    }
    if (connection.service === 'anthropic') await connectionModels(connection.id).catch(() => []);
    const unseen = items.slice(record.historyItems);
    const parts = [
      record.summary
        ? `Summary of this conversation so far:\n${record.summary}\n\nThe user's new message:`
        : null,
      record.summary ? null : carriedBlock(unseen),
      preface + text,
    ].filter(Boolean);
    record.history.push({ role: 'user', text: parts.join('\n\n') });
    record.summary = null;
    const report = await runApiTurn({
      provider,
      model,
      system: withStanding(systemPrompt(root, process.platform), record.standingText),
      history: record.history,
      tools: [...TOOLS, ...APP_TOOLS],
      signal,
      sink,
      describeError,
    });
    const window = fallbackWindow(connection, report.model);
    return {
      ...base,
      model: report.model || model,
      context: report.usage === null ? record.context : { tokens: report.usage, window },
      error: report.error,
      setup: report.setup,
    };
  }

  const cli = await cliFor(connection);
  if (!cli) {
    const name = SERVICES[connection.service].cli!.name;
    return {
      ...base,
      context: null,
      error: `${name} is not installed on this computer`,
      setup: true,
    };
  }
  const cwd = await cliFolder(root);
  const session = record.sessions[connection.id] ?? null;
  const seen = session ? (record.sessionItems[connection.id] ?? 0) : 0;
  const carried = carriedBlock(items.slice(seen));
  const prompt = [carried, preface + text].filter(Boolean).join('\n\n');
  const instructions = withStanding(cliPrompt(root), record.standingText);
  const effort = await getSetting('agent.effort');

  if (connection.service === 'claude-code') {
    const options = {
      program: cli.program,
      env: cli.env,
      cwd,
      model,
      effort: CLAUDE_EFFORTS.has(effort) ? effort : null,
      resume: session,
      systemFile: await systemFile(record, instructions),
      signal,
      appTools: { server: appToolServer(), readOnly: readOnlyAppTools() },
    };
    let report = await runClaudeTurn(options, prompt, sink);
    if (report.error && session && /no conversation found/i.test(report.error)) {
      // Claude Code no longer has the session: start one that carries the whole conversation.
      delete record.sessions[connection.id];
      const fresh = [carriedBlock(items), preface + text].filter(Boolean).join('\n\n');
      report = await runClaudeTurn({ ...options, resume: null }, fresh, sink);
    }
    if (report.sessionId) record.sessions[connection.id] = report.sessionId;
    if (report.signedOut) await markSignedOut(connection.id, report.error ?? 'Signed out');
    return {
      ...base,
      model: report.model || model,
      context: report.context ?? record.context,
      error: report.error,
      setup: Boolean(report.signedOut),
    };
  }

  const report = await runCodexTurn(
    {
      program: cli.program,
      env: cli.env,
      cwd,
      model: record.model,
      effort: await codexEffort(connection, record.model),
      thread: session,
      instructions,
      signal,
      appTools: appToolServer(),
    },
    prompt,
    sink,
  );
  if (report.sessionId) record.sessions[connection.id] = report.sessionId;
  if (report.signedOut) await markSignedOut(connection.id, report.error ?? 'Signed out');
  return {
    ...base,
    model: report.model || model,
    context: report.context ?? record.context,
    error: report.error,
    setup: Boolean(report.signedOut),
  };
}

const SUMMARY_PROMPT =
  "Summarize the conversation below so it can carry on from the summary alone. Keep the goal, what was done and where (files, commands, training runs, models), decisions and why, the user's standing instructions in their own words, and what is left or in progress. Plain sentences or short hyphen bullets, at most 400 words. Never use em dashes or en dashes.\n\n";

/** Shrinks a conversation: the CLIs compact their own sessions; an API conversation is
 *  replaced by a summary its model writes. */
export async function compactConversation(
  record: ConversationRecord,
  items: AgentItem[],
  root: string | null,
  signal: AbortSignal,
): Promise<CompactReport & { context: ContextSize | null }> {
  let connection: Connection;
  try {
    connection = await connectionOf(record);
  } catch (error) {
    return { before: null, after: null, error: (error as Error).message, context: null };
  }
  const model = record.model || connectionModel(connection);
  const window = record.context?.window ?? fallbackWindow(connection, model);
  const session = record.sessions[connection.id] ?? null;

  if (SERVICES[connection.service].kind !== 'subscription') {
    const answer = await oneShot(
      record,
      `${SUMMARY_PROMPT}${digestOf(digestEntries(items))}`,
      root,
      signal,
    );
    if (answer.error) return { before: null, after: null, error: answer.error, context: null };
    const before = record.context?.tokens ?? null;
    record.history = [];
    record.historyItems = items.length;
    record.summary = answer.text.trim();
    // Characters over four is close enough until the next reply measures it.
    const after = Math.round(
      (record.summary.length + systemPrompt(root, process.platform).length) / 4,
    );
    return { before, after, error: null, context: { tokens: after, window } };
  }

  if (!session)
    return { before: null, after: null, error: 'Nothing to compact yet', context: null };
  const cli = await cliFor(connection);
  if (!cli) return { before: null, after: null, error: 'The CLI is not installed', context: null };
  const cwd = await cliFolder(root);
  const instructions = withStanding(cliPrompt(root), record.standingText);
  const report =
    connection.service === 'claude-code'
      ? await compactClaude({
          program: cli.program,
          env: cli.env,
          cwd,
          model,
          effort: null,
          resume: session,
          systemFile: await systemFile(record, instructions),
          signal,
        })
      : await compactCodex({
          program: cli.program,
          env: cli.env,
          cwd,
          model: record.model,
          effort: null,
          thread: session,
          instructions,
          signal,
        });
  return {
    ...report,
    context: report.after !== null ? { tokens: report.after, window } : null,
  };
}

/** One answer with no tools on the conversation's connection, for a handoff. */
export async function oneShot(
  record: ConversationRecord,
  prompt: string,
  root: string | null,
  signal: AbortSignal,
): Promise<OneShot> {
  let connection: Connection;
  try {
    connection = await connectionOf(record);
  } catch (error) {
    return { text: '', error: (error as Error).message };
  }
  const model = record.model || connectionModel(connection);
  if (SERVICES[connection.service].kind !== 'subscription') {
    try {
      const provider = await apiProvider(connection, model);
      return await apiOneShot(
        provider,
        'You read a conversation and write exactly what is asked.',
        prompt,
        signal,
        describeError,
      );
    } catch (error) {
      return { text: '', error: (error as Error).message };
    }
  }
  const cli = await cliFor(connection);
  if (!cli) return { text: '', error: 'The CLI is not installed' };
  const cwd = await cliFolder(root);
  if (connection.service === 'claude-code') {
    return claudeOneShot(
      { program: cli.program, env: cli.env, cwd, model, effort: 'low', signal },
      prompt,
    );
  }
  return codexOneShot(
    { program: cli.program, env: cli.env, cwd, model: record.model, effort: 'low', signal },
    prompt,
  );
}
