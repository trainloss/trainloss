import type { AgentItem, ContextSize } from '@shared/agent';
import type { ConversationRecord } from './conversations';

export type ToolItem = Extract<AgentItem, { kind: 'tool' }>;
export type AssistantItem = Extract<AgentItem, { kind: 'assistant' }>;

/** Where a turn sends what it produces. */
export interface TurnSink {
  /** Adds or replaces an item; `now` false batches streamed text. */
  put(item: AgentItem, now?: boolean): void;
  /** Shows a call for the user to allow or deny and waits for the answer. */
  approve(item: ToolItem): Promise<boolean>;
}

/** How a turn on a CLI ended. */
export interface TurnReport {
  /** The CLI's session or thread, to resume on the next turn. */
  sessionId: string | null;
  /** The conversation's size after the turn's last model call. */
  context: ContextSize | null;
  model: string;
  /** What went wrong, for the caller to show. Null when the turn went through. */
  error: string | null;
  /** The sign-in is gone: the connection has to sign in again. */
  signedOut?: boolean;
}

export interface CompactReport {
  before: number | null;
  after: number | null;
  error: string | null;
}

/** A model call with no tools, for a handoff or a summary. */
export interface OneShot {
  text: string;
  error: string | null;
}

/** The argument shown with a tool call, from the fields tools commonly use. */
export function subjectOf(input: Record<string, unknown>): string {
  for (const key of [
    'file_path',
    'path',
    'command',
    'pattern',
    'url',
    'query',
    'notebook_path',
    'source',
    'paper',
    'description',
  ]) {
    const value = input[key];
    if (typeof value === 'string' && value.trim())
      return value.trim().split('\n')[0]!.slice(0, 200);
    if (Array.isArray(value) && value.every((part) => typeof part === 'string')) {
      return value.join(' ').slice(0, 200);
    }
  }
  // A model entry from TrainLoss's tools goes by its name.
  const entry = input['entry'];
  if (entry && typeof entry === 'object' && !Array.isArray(entry)) {
    const name = (entry as Record<string, unknown>)['name'];
    if (typeof name === 'string' && name.trim()) return name.trim().slice(0, 200);
  }
  return '';
}

/** Text out of a tool result, which may be a string or a list of content parts. */
export function resultText(content: unknown): string {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map((part) =>
        part && typeof part === 'object' && typeof (part as { text?: unknown }).text === 'string'
          ? (part as { text: string }).text
          : '',
      )
      .filter(Boolean)
      .join('\n');
  }
  return '';
}

/** Tool output kept on an item, so a long one does not weigh on the window. */
export const OUTPUT_LIMIT = 20_000;

export function clipOutput(text: string): string {
  return text.length > OUTPUT_LIMIT ? `${text.slice(0, OUTPUT_LIMIT)}\n[cut]` : text;
}

export interface TurnOutcome {
  connectionId: string;
  /** The turn ran through TrainLoss's own tool loop. */
  api: boolean;
  model: string;
  context: ContextSize | null;
  error: string | null;
  /** The error is fixed in Settings. */
  setup: boolean;
}

/** Marks what the turn's side of the conversation has seen once the turn is in. */
export function noteSeen(
  record: ConversationRecord,
  outcome: TurnOutcome,
  itemCount: number,
): void {
  if (outcome.api) record.historyItems = itemCount;
  else if (record.sessions[outcome.connectionId] !== undefined) {
    record.sessionItems[outcome.connectionId] = itemCount;
  }
}
