import Anthropic from '@anthropic-ai/sdk';
import { DEFAULT_ANTHROPIC_MODEL } from '@shared/agent';
import type { ToolCall, Provider, Turn, TurnRequest, TurnResult } from './types';

type ContentBlock = Anthropic.Beta.BetaContentBlock;
type MessageParam = Anthropic.Beta.BetaMessageParam;
type ToolParam = Anthropic.Beta.BetaTool;

const MAX_TOKENS = 64_000;
/** A reply that breaks off part-way is asked for again this many times. */
const RETRIES = 2;

export type Effort = 'low' | 'medium' | 'high' | 'xhigh' | 'max';

/** Models that can fall back to another model when they decline a request. */
const FALLBACK_MODELS = new Set([
  'claude-fable-5-2',
  'claude-fable-5-1',
  'claude-opus-5-5',
  'claude-opus-5',
  'claude-sonnet-5-5',
]);

export interface Capabilities {
  /** Adaptive thinking with a summarized display. */
  adaptive: boolean;
  /** The effort setting, and whether it goes up to `xhigh`. */
  effort: boolean;
  xhigh: boolean;
  /** Server-side refusal fallbacks. */
  fallbacks: boolean;
}

/**
 * What the API accepts for a model, from its id. Ids the table does not know, such as
 * older models, are sent without these options.
 */
export function capabilities(model: string): Capabilities {
  const match = /^claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d+))?/.exec(model);
  const none = { adaptive: false, effort: false, xhigh: false, fallbacks: false };
  if (!match) return none;
  const family = match[1]!;
  const major = Number(match[2]);
  const minor = Number(match[3] ?? 0);
  const fallbacks = FALLBACK_MODELS.has(model);
  if (family === 'fable' || family === 'mythos') {
    return { adaptive: true, effort: true, xhigh: true, fallbacks };
  }
  if (family === 'haiku') {
    return major >= 5 ? { adaptive: true, effort: true, xhigh: true, fallbacks } : none;
  }
  if (major > 4 || (major === 4 && minor >= 7)) {
    return { adaptive: true, effort: true, xhigh: true, fallbacks };
  }
  if (major === 4 && minor === 6) return { adaptive: true, effort: true, xhigh: false, fallbacks };
  return none;
}

/** Tool ids from other providers may use characters this API rejects. */
export function toolId(id: string): string {
  return id.replace(/[^A-Za-z0-9_-]/g, '_');
}

/**
 * The content to send back for an assistant message. After a fallback, the blocks before
 * the last `fallback` block came from a model that declined: its reasoning and tool calls
 * are left out, its text stays, and the `fallback` block stays where it was.
 */
export function echoContent(content: ContentBlock[]): ContentBlock[] {
  const boundary = content.map((block) => block.type).lastIndexOf('fallback');
  if (boundary === -1) return content;
  return content.filter(
    (block, index) => index >= boundary || block.type === 'text' || block.type === 'fallback',
  );
}

/** Tool calls to run: only those after the last fallback boundary. */
export function callsOf(content: ContentBlock[]): ToolCall[] {
  const boundary = content.map((block) => block.type).lastIndexOf('fallback');
  return content
    .slice(boundary + 1)
    .filter((block): block is Anthropic.Beta.BetaToolUseBlock => block.type === 'tool_use')
    .map((block) => ({
      id: block.id,
      name: block.name,
      input:
        block.input && typeof block.input === 'object' && !Array.isArray(block.input)
          ? (block.input as Record<string, unknown>)
          : {},
    }));
}

export function toMessages(history: Turn[]): MessageParam[] {
  const messages: MessageParam[] = [];
  for (const turn of history) {
    if (turn.role === 'user') {
      messages.push({ role: 'user', content: turn.text });
    } else if (turn.role === 'tools') {
      messages.push({
        role: 'user',
        content: turn.results.map((result) => ({
          type: 'tool_result' as const,
          tool_use_id: toolId(result.id),
          content: result.output,
          is_error: result.isError,
        })),
      });
    } else if (turn.format === 'anthropic') {
      // Sent back unchanged, so thinking blocks keep their signatures.
      messages.push({ role: 'assistant', content: turn.native as ContentBlock[] });
    } else {
      const content: Anthropic.Beta.BetaContentBlockParam[] = [];
      if (turn.text) content.push({ type: 'text', text: turn.text });
      for (const call of turn.calls) {
        content.push({ type: 'tool_use', id: toolId(call.id), name: call.name, input: call.input });
      }
      if (content.length) messages.push({ role: 'assistant', content });
    }
  }
  return messages;
}

/** The context after a call: what went in, cached or not, and what came out. */
export function usageOf(usage: Anthropic.Beta.BetaUsage | null | undefined): number | null {
  if (!usage) return null;
  return (
    (usage.input_tokens ?? 0) +
    (usage.cache_creation_input_tokens ?? 0) +
    (usage.cache_read_input_tokens ?? 0) +
    (usage.output_tokens ?? 0)
  );
}

export interface AnthropicModel {
  id: string;
  name: string;
  window: number | null;
}

/** The models the key can use, with their context windows. */
export async function anthropicModels(apiKey: string, baseUrl: string): Promise<AnthropicModel[]> {
  const client = new Anthropic({ apiKey, baseURL: baseUrl || undefined });
  const models: AnthropicModel[] = [];
  for await (const model of client.models.list({ limit: 100 })) {
    if ((model as { lifecycle?: string }).lifecycle === 'retired') continue;
    models.push({
      id: model.id,
      name: model.display_name,
      window: (model as { max_input_tokens?: number | null }).max_input_tokens ?? null,
    });
  }
  return models;
}

export interface AnthropicOptions {
  apiKey: string;
  model: string;
  /** Empty for the Claude API. */
  baseUrl: string;
  effort: Effort;
}

export function anthropicProvider(options: AnthropicOptions): Provider {
  const client = new Anthropic({ apiKey: options.apiKey, baseURL: options.baseUrl || undefined });
  const model = options.model || DEFAULT_ANTHROPIC_MODEL;
  const caps = capabilities(model);
  // A proxy in front of the API may reject fields it does not know.
  const direct = !options.baseUrl;

  return {
    async turn(request: TurnRequest): Promise<TurnResult> {
      const tools: ToolParam[] = request.tools.map((tool) => ({
        name: tool.name,
        description: tool.description,
        input_schema: { ...tool.schema },
        ...(direct ? { eager_input_streaming: true } : {}),
      }));
      const effort = options.effort === 'xhigh' && !caps.xhigh ? 'high' : options.effort;
      const params: Anthropic.Beta.MessageCreateParamsStreaming = {
        model,
        max_tokens: MAX_TOKENS,
        stream: true,
        system: request.system,
        ...(tools.length ? { tools } : {}),
        messages: toMessages(request.history),
        cache_control: { type: 'ephemeral' },
        ...(caps.adaptive ? { thinking: { type: 'adaptive', display: 'summarized' } } : {}),
        ...(caps.effort ? { output_config: { effort } } : {}),
        ...(caps.fallbacks && direct
          ? { betas: ['server-side-fallback-2026-07-01'], fallbacks: 'default' }
          : {}),
      };

      for (let attempt = 0; ; attempt += 1) {
        const stream = client.beta.messages.stream(params, { signal: request.signal });
        stream.on('text', (delta) => request.onText(delta));
        stream.on('streamEvent', (event) => {
          if (event.type === 'content_block_delta' && event.delta.type === 'thinking_delta') {
            request.onThinking(event.delta.thinking);
          }
        });
        let message: Anthropic.Beta.BetaMessage;
        try {
          message = await stream.finalMessage();
        } catch (error) {
          // A reply breaks off when its connection drops or, with eager input streaming,
          // when a tool input is not valid JSON. Other API errors would only repeat, and
          // the SDK itself tries again when no reply begins.
          const dropped = stream.response && error instanceof Anthropic.APIConnectionError;
          if (
            (error instanceof Anthropic.APIError && !dropped) ||
            request.signal.aborted ||
            attempt >= RETRIES
          ) {
            throw error;
          }
          request.onRestart();
          continue;
        }

        const content = echoContent(message.content);
        const calls = callsOf(message.content);
        const text = content
          .filter((block): block is Anthropic.Beta.BetaTextBlock => block.type === 'text')
          .map((block) => block.text)
          .join('');
        const turn = {
          role: 'assistant' as const,
          format: 'anthropic' as const,
          model: message.model,
          text,
          calls,
          native: content,
        };
        const usage = usageOf(message.usage);
        const details = message.stop_details;
        switch (message.stop_reason) {
          case 'refusal':
            return {
              turn,
              stop: 'refusal',
              model: message.model,
              detail: (details?.type === 'refusal' && details.category) || undefined,
              usage,
            };
          case 'max_tokens':
          case 'model_context_window_exceeded':
            return { turn, stop: 'length', model: message.model, usage };
          case 'tool_use':
            return { turn, stop: calls.length ? 'tools' : 'end', model: message.model, usage };
          default:
            return { turn, stop: 'end', model: message.model, usage };
        }
      }
    },
  };
}

/** A message for errors from this API that a user can act on. */
export function anthropicError(error: unknown): string | null {
  if (error instanceof Anthropic.AuthenticationError) return 'Anthropic rejected the API key';
  if (error instanceof Anthropic.PermissionDeniedError) {
    return 'The Anthropic API key does not have access to this model';
  }
  if (error instanceof Anthropic.NotFoundError)
    return 'Anthropic does not have a model with this id';
  if (error instanceof Anthropic.RateLimitError)
    return 'Anthropic rate limit reached. Try again shortly.';
  if (error instanceof Anthropic.APIError) return error.message;
  return null;
}
