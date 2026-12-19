import OpenAI from 'openai';
import type { Provider, ToolCall, Turn, TurnRequest, TurnResult } from './types';

type ChatMessage = OpenAI.Chat.ChatCompletionMessageParam;
type Chunk = OpenAI.Chat.ChatCompletionChunk;

/** Google's endpoint that accepts the OpenAI Chat Completions format. */
export const GOOGLE_OPENAI_BASE_URL = 'https://generativelanguage.googleapis.com/v1beta/openai/';

type JsonObject = Record<string, unknown>;

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Merges a streamed fragment into what came before: strings in `append` fields are
 * concatenated, nested objects are merged, and other values replace earlier ones.
 */
function merge(target: JsonObject, delta: JsonObject, append: Set<string>, path = ''): void {
  for (const [key, value] of Object.entries(delta)) {
    if (value === null || value === undefined) continue;
    const field = path ? `${path}.${key}` : key;
    const current = target[key];
    if (typeof value === 'string' && append.has(field) && typeof current === 'string') {
      target[key] = current + value;
    } else if (isObject(value)) {
      const inner = isObject(current) ? current : {};
      merge(inner, value, append, field);
      target[key] = inner;
    } else {
      target[key] = value;
    }
  }
}

/** Arguments stream in pieces; a name arrives whole, and some servers repeat it. */
const APPENDED = new Set(['function.arguments']);

/** Builds one assistant message from streamed chunks. */
export class ChunkAccumulator {
  text = '';
  thinking = '';
  finish: string | null = null;
  model = '';
  /** Tokens in and out, from the last chunk when the server sends usage. */
  usage: number | null = null;
  /** Tool calls as the server sent them, keyed by index, extra fields included. */
  readonly calls = new Map<number, JsonObject>();

  add(chunk: Chunk): { text: string; thinking: string } {
    if (chunk.model) this.model = chunk.model;
    if (chunk.usage) {
      this.usage = (chunk.usage.prompt_tokens ?? 0) + (chunk.usage.completion_tokens ?? 0);
    }
    const choice = chunk.choices[0];
    if (!choice) return { text: '', thinking: '' };
    if (choice.finish_reason) this.finish = choice.finish_reason;
    const delta = choice.delta as JsonObject;
    const text = typeof delta['content'] === 'string' ? delta['content'] : '';
    // Some compatible servers stream reasoning in a field of their own.
    const reasoning = delta['reasoning_content'] ?? delta['reasoning'];
    const thinking = typeof reasoning === 'string' ? reasoning : '';
    this.text += text;
    this.thinking += thinking;
    const toolCalls = delta['tool_calls'];
    if (Array.isArray(toolCalls)) {
      for (const part of toolCalls as JsonObject[]) {
        const index = typeof part['index'] === 'number' ? part['index'] : this.calls.size;
        const call = this.calls.get(index) ?? {};
        const { index: _index, ...rest } = part;
        // Fields the server adds, such as Gemini's thought signatures, are kept so they
        // can be sent back unchanged.
        merge(call, rest, APPENDED);
        this.calls.set(index, call);
      }
    }
    return { text, thinking };
  }

  /** The tool calls in order, with their arguments parsed. */
  toolCalls(): ToolCall[] {
    return [...this.calls.entries()]
      .sort(([a], [b]) => a - b)
      .map(([index, call]) => {
        const fn = isObject(call['function']) ? call['function'] : {};
        const id = typeof call['id'] === 'string' ? call['id'] : `call_${index}`;
        const name = typeof fn['name'] === 'string' ? fn['name'] : '';
        const args = typeof fn['arguments'] === 'string' ? fn['arguments'] : '';
        try {
          const input: unknown = args.trim() ? JSON.parse(args) : {};
          if (!isObject(input)) return { id, name, input: {}, invalid: args };
          return { id, name, input };
        } catch {
          return { id, name, input: {}, invalid: args };
        }
      });
  }

  /** The assistant message to send back on later requests. */
  native(): JsonObject {
    const calls = [...this.calls.entries()]
      .sort(([a], [b]) => a - b)
      .map(([index, call]) => ({ type: 'function', ...call, id: call['id'] ?? `call_${index}` }));
    return {
      role: 'assistant',
      content: this.text || null,
      ...(calls.length ? { tool_calls: calls } : {}),
    };
  }
}

export function toChatMessages(system: string, history: Turn[]): ChatMessage[] {
  const messages: ChatMessage[] = [{ role: 'system', content: system }];
  for (const turn of history) {
    if (turn.role === 'user') {
      messages.push({ role: 'user', content: turn.text });
    } else if (turn.role === 'tools') {
      for (const result of turn.results) {
        messages.push({ role: 'tool', tool_call_id: result.id, content: result.output });
      }
    } else if (turn.format === 'openai') {
      messages.push(turn.native as ChatMessage);
    } else {
      messages.push({
        role: 'assistant',
        content: turn.text || null,
        ...(turn.calls.length
          ? {
              tool_calls: turn.calls.map((call) => ({
                id: call.id,
                type: 'function' as const,
                function: { name: call.name, arguments: JSON.stringify(call.input) },
              })),
            }
          : {}),
      });
    }
  }
  return messages;
}

export interface OpenAIOptions {
  apiKey: string;
  model: string;
  baseUrl: string;
  /** Ask the server for usage on the last chunk. Not every compatible server takes it. */
  usage?: boolean;
}

/** The models a key or server lists. */
export async function openAIModels(apiKey: string, baseUrl: string): Promise<string[]> {
  const client = new OpenAI({ apiKey, baseURL: baseUrl || undefined });
  const ids: string[] = [];
  for await (const model of client.models.list()) ids.push(model.id.replace(/^models\//, ''));
  return ids.sort();
}

/** OpenAI, Google through its compatible endpoint, and other compatible servers. */
export function openAIProvider(options: OpenAIOptions): Provider {
  const client = new OpenAI({ apiKey: options.apiKey, baseURL: options.baseUrl || undefined });
  return {
    async turn(request: TurnRequest): Promise<TurnResult> {
      const stream = await client.chat.completions.create(
        {
          model: options.model,
          stream: true,
          ...(options.usage ? { stream_options: { include_usage: true } } : {}),
          messages: toChatMessages(request.system, request.history),
          // A call with no tools, such as a handoff, sends none: some servers refuse an
          // empty list.
          ...(request.tools.length
            ? {
                tools: request.tools.map((tool) => ({
                  type: 'function' as const,
                  function: {
                    name: tool.name,
                    description: tool.description,
                    parameters: { ...tool.schema },
                  },
                })),
              }
            : {}),
        },
        { signal: request.signal },
      );
      const accumulator = new ChunkAccumulator();
      for await (const chunk of stream) {
        const { text, thinking } = accumulator.add(chunk);
        if (text) request.onText(text);
        if (thinking) request.onThinking(thinking);
      }
      const calls = accumulator.toolCalls();
      const model = accumulator.model || options.model;
      const turn = {
        role: 'assistant' as const,
        format: 'openai' as const,
        model,
        text: accumulator.text,
        calls,
        native: accumulator.native(),
      };
      const usage = accumulator.usage;
      if (accumulator.finish === 'content_filter') return { turn, stop: 'refusal', model, usage };
      if (accumulator.finish === 'length') return { turn, stop: 'length', model, usage };
      return { turn, stop: calls.length ? 'tools' : 'end', model, usage };
    },
  };
}

/** A message for errors from these APIs that a user can act on. */
export function openAIError(error: unknown, provider: string): string | null {
  if (error instanceof OpenAI.AuthenticationError) return `${provider} rejected the API key`;
  if (error instanceof OpenAI.NotFoundError)
    return `${provider} does not have a model with this id`;
  if (error instanceof OpenAI.RateLimitError)
    return `${provider} rate limit reached. Try again shortly.`;
  if (error instanceof OpenAI.APIError) return error.message;
  return null;
}
