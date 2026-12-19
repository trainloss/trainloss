/** A problem with the agent's settings, such as a missing API key. */
export class SetupError extends Error {}

/** A JSON Schema object for a tool's input. */
export interface InputSchema {
  type: 'object';
  properties: Record<string, { type: string; description: string }>;
  required: string[];
  additionalProperties: false;
}

export interface ToolCall {
  id: string;
  name: string;
  input: Record<string, unknown>;
  /** Set when the arguments could not be parsed; the call is not run. */
  invalid?: string;
}

export interface ToolResult {
  id: string;
  output: string;
  isError: boolean;
}

/** The wire format a provider speaks. */
export type ProviderFormat = 'anthropic' | 'openai';

/**
 * One turn of the conversation, kept in a form any provider can read. An assistant turn
 * also keeps the provider's own message, which that provider gets back unchanged, so
 * reasoning blocks and signatures survive the round trip.
 */
export type Turn =
  | { role: 'user'; text: string }
  | {
      role: 'assistant';
      format: ProviderFormat;
      model: string;
      text: string;
      calls: ToolCall[];
      native: unknown;
    }
  | { role: 'tools'; results: ToolResult[] };

export type AssistantTurn = Extract<Turn, { role: 'assistant' }>;

export interface ToolDefinition {
  name: string;
  description: string;
  schema: InputSchema;
}

export interface Tool extends ToolDefinition {
  /** Tools that change files or run programs wait for the user's approval. */
  needsApproval: boolean;
  /** The argument shown with the call, such as its path. */
  subject: string;
  /** What the call is about, when no single string argument says it. */
  describe?(input: Record<string, unknown>): string;
  run(input: Record<string, unknown>, signal: AbortSignal): Promise<string>;
}

export interface TurnRequest {
  system: string;
  history: Turn[];
  tools: ToolDefinition[];
  signal: AbortSignal;
  onText(delta: string): void;
  onThinking(delta: string): void;
  /** The turn is being requested again; text shown so far should be cleared. */
  onRestart(): void;
}

export interface TurnResult {
  turn: AssistantTurn;
  /**
   * `tools`: run `turn.calls` and continue. `refusal`: the model declined. `length`: the
   * output limit cut the turn off. `end`: the turn is complete.
   */
  stop: 'end' | 'tools' | 'refusal' | 'length';
  /** The model that produced the turn, which differs after a fallback. */
  model: string;
  detail?: string;
  /** Tokens in the context after this call, what went in and what came out, when the
   *  provider reports usage. */
  usage?: number | null;
}

export interface Provider {
  turn(request: TurnRequest): Promise<TurnResult>;
}
