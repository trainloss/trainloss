import { randomUUID } from 'node:crypto';
import type { AssistantItem, ToolItem, TurnSink } from './backend';
import { invalidInput } from './input';
import {
  SetupError,
  type Provider,
  type Tool,
  type ToolCall,
  type ToolResult,
  type Turn,
} from './types';

/** Model turns allowed for one message, so a loop of tool calls ends. */
export const MAX_TURNS = 40;

export interface ApiTurnOptions {
  provider: Provider;
  model: string;
  system: string;
  /** The conversation so far; the turn appends to it. Providers get earlier turns back
   *  exactly as they produced them. */
  history: Turn[];
  tools: Tool[];
  signal: AbortSignal;
  sink: TurnSink;
  /** A message for an error from a provider, or null to show the error's own message. */
  describeError(error: unknown): string | null;
}

export interface ApiTurnReport {
  /** Tokens in the context after the last call, when the provider reported usage. */
  usage: number | null;
  model: string;
  error: string | null;
  /** The error is fixed in Settings, such as a missing key. */
  setup: boolean;
}

/** Answers tool calls left without results, so the history stays valid to send. */
export function closeOpenCalls(history: Turn[]): void {
  const last = history[history.length - 1];
  if (last?.role !== 'assistant' || !last.calls.length) return;
  history.push({
    role: 'tools',
    results: last.calls.map((call) => ({
      id: call.id,
      output: 'The user stopped the agent before this call ran.',
      isError: true,
    })),
  });
}

async function runCall(call: ToolCall, options: ApiTurnOptions): Promise<ToolResult> {
  const tool = options.tools.find((candidate) => candidate.name === call.name);
  const subject = tool?.describe ? tool.describe(call.input) : tool ? call.input[tool.subject] : '';
  let item: ToolItem = {
    kind: 'tool',
    // Some servers reuse call ids across turns; the item needs its own.
    id: randomUUID(),
    name: call.name,
    subject: typeof subject === 'string' ? subject : '',
    input: call.input,
    status: 'running',
    output: '',
  };
  const finish = (status: 'done' | 'error' | 'denied', output: string): ToolResult => {
    item = { ...item, status, output };
    options.sink.put(item);
    return { id: call.id, output, isError: status !== 'done' };
  };

  if (call.invalid !== undefined) {
    return finish('error', JSON.stringify({ INVALID_JSON: call.invalid }));
  }
  if (!tool) return finish('error', `There is no tool named ${call.name}`);
  const problem = invalidInput(tool, call.input);
  if (problem) return finish('error', `Invalid input: ${problem}`);
  if (options.signal.aborted) {
    return finish('denied', 'The user stopped the agent before this call ran.');
  }

  if (tool.needsApproval) {
    item = { ...item, status: 'approval' };
    options.sink.put(item);
    const allowed = await options.sink.approve(item);
    if (!allowed) return finish('denied', 'The user denied this call.');
    item = { ...item, status: 'running' };
  }
  options.sink.put(item);
  try {
    return finish('done', await tool.run(call.input, options.signal));
  } catch (error) {
    return finish('error', (error as Error).message);
  }
}

/**
 * One message's worth of model turns on an API: the model answers, its tool calls run
 * (those that change something after the user allows them), and the results go back
 * until it stops calling tools.
 */
export async function runApiTurn(options: ApiTurnOptions): Promise<ApiTurnReport> {
  const { history, signal } = options;
  let usage: number | null = null;
  let model = options.model;
  try {
    for (let turns = 0; turns < MAX_TURNS && !signal.aborted; turns += 1) {
      let item: AssistantItem = {
        kind: 'assistant',
        id: randomUUID(),
        text: '',
        thinking: '',
        model,
      };
      const result = await options.provider.turn({
        system: options.system,
        history,
        tools: options.tools,
        signal,
        onText: (delta) => {
          item = { ...item, text: item.text + delta };
          options.sink.put(item, false);
        },
        onThinking: (delta) => {
          item = { ...item, thinking: item.thinking + delta };
          options.sink.put(item, false);
        },
        onRestart: () => {
          item = { ...item, text: '', thinking: '' };
          options.sink.put(item);
        },
      });
      model = result.model;
      if (result.usage !== undefined && result.usage !== null) usage = result.usage;
      item = { ...item, model: result.model, text: item.text || result.turn.text };
      if (item.text || item.thinking) options.sink.put(item);
      history.push(result.turn);

      if (result.stop === 'refusal') {
        closeOpenCalls(history);
        const error = result.detail
          ? `The model declined this request (${result.detail})`
          : 'The model declined this request';
        return { usage, model, error, setup: false };
      }
      if (result.stop === 'length') {
        closeOpenCalls(history);
        return { usage, model, error: 'The reply reached the output limit', setup: false };
      }
      if (result.stop !== 'tools') return { usage, model, error: null, setup: false };

      const results: ToolResult[] = [];
      for (const call of result.turn.calls) results.push(await runCall(call, options));
      history.push({ role: 'tools', results });
    }
    return {
      usage,
      model,
      error: signal.aborted ? null : `Stopped after ${MAX_TURNS} model turns`,
      setup: false,
    };
  } catch (error) {
    closeOpenCalls(history);
    if (error instanceof SetupError) return { usage, model, error: error.message, setup: true };
    if (signal.aborted) return { usage, model, error: null, setup: false };
    const message = options.describeError(error) ?? (error as Error).message ?? String(error);
    return { usage, model, error: message, setup: false };
  }
}

/** A model call with no tools, for a handoff or a summary. */
export async function apiOneShot(
  provider: Provider,
  system: string,
  prompt: string,
  signal: AbortSignal,
  describeError: (error: unknown) => string | null,
): Promise<{ text: string; error: string | null }> {
  try {
    const result = await provider.turn({
      system,
      history: [{ role: 'user', text: prompt }],
      tools: [],
      signal,
      onText: () => undefined,
      onThinking: () => undefined,
      onRestart: () => undefined,
    });
    if (result.stop === 'refusal') return { text: '', error: 'The model declined' };
    return { text: result.turn.text, error: null };
  } catch (error) {
    return { text: '', error: describeError(error) ?? (error as Error).message };
  }
}
