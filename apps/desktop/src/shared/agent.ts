import type { PaperRef } from './papers';

/** Used when an Anthropic API connection names no model. */
export const DEFAULT_ANTHROPIC_MODEL = 'claude-opus-5-5';

/**
 * The agent's conversation as the renderer shows it. The main process owns the
 * conversation and sends each changed item; the renderer replaces items by id.
 */

export type ToolStatus =
  /** Waiting for the user to allow or deny it. */
  'approval' | 'running' | 'done' | 'error' | 'denied';

/** A conversation's size: tokens in its context and the model's window. */
export interface ContextSize {
  tokens: number;
  window: number | null;
}

export type AgentItem =
  | {
      kind: 'user';
      id: string;
      text: string;
      /** Titles of the papers attached to the message. */
      papers?: string[];
    }
  | {
      kind: 'assistant';
      id: string;
      text: string;
      /** A summary of the model's reasoning, where the provider returns one. */
      thinking: string;
      model: string;
    }
  | {
      kind: 'tool';
      id: string;
      name: string;
      /** The argument that identifies the call, such as a path or a command. */
      subject: string;
      input: Record<string, unknown>;
      status: ToolStatus;
      output: string;
    }
  | {
      kind: 'error';
      id: string;
      message: string;
      /** Set when changing a setting fixes the error. */
      action?: 'settings';
    }
  | {
      /** A line from TrainLoss itself: a context reading, a compaction, a handoff. */
      kind: 'notice';
      id: string;
      text: string;
      /** Drawn as a bar of how full the context is. */
      context?: ContextSize;
      /** What the user picked when the Ask threshold was reached. */
      picked?: string;
    };

/** Settings > Agent > Auto conversations. */
export type ConversationMode = 'auto' | 'ask' | 'off';

/** The share of the context window at which Auto starts a new conversation. */
export const AUTO_PERCENT = 45;

/** What a prompt waiting at the Ask threshold can do. */
export type ContextChoice = 'continue' | 'compact' | 'new' | 'handoff';

export const CONTEXT_CHOICES: { id: ContextChoice; label: string; detail: string }[] = [
  {
    id: 'continue',
    label: 'Continue',
    detail: 'Send the message in this conversation as it is.',
  },
  {
    id: 'compact',
    label: 'Compact',
    detail: 'Shrink this conversation to a summary first, then send.',
  },
  {
    id: 'new',
    label: 'New conversation',
    detail: 'Start fresh, carrying nothing over.',
  },
  {
    id: 'handoff',
    label: 'Hand off',
    detail: 'Start fresh with your standing instructions and where the work stands.',
  },
];

/** A conversation as lists show it. */
export interface ConversationSummary {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  connectionId: string | null;
  model: string;
  context: ContextSize | null;
  /** Retired conversations are kept to read; new messages start a new one. */
  retired: boolean;
  /** The conversation this one took over from, by a handoff. */
  previousId: string | null;
  previousTitle: string | null;
  /** What this conversation started from: the handoff it was given. */
  standingText: string | null;
  /** Messages in it. */
  turns: number;
}

/** The connection and model the next message goes to. A null connection is the default
 *  one; an empty model is the connection's own. */
export interface AgentChoice {
  connectionId: string | null;
  model: string;
}

export interface AgentState {
  conversation: ConversationSummary | null;
  choice: AgentChoice;
  items: AgentItem[];
  running: boolean;
  /** What TrainLoss is doing between turns: "Preparing handoff", "Compacting". */
  status: string | null;
  /** A message waiting at the Ask threshold for the user to pick what happens. */
  waiting: { text: string; context: ContextSize } | null;
  /** The previous conversation's messages, when it gave way during this session. */
  earlier: { title: string; items: AgentItem[] } | null;
}

export interface AgentUpdate {
  /** Items to add or replace, by id. */
  items?: AgentItem[];
  running?: boolean;
  /** Replaces the whole state: another conversation is shown. */
  state?: AgentState;
  conversation?: ConversationSummary | null;
  choice?: AgentChoice;
  status?: string | null;
  waiting?: AgentState['waiting'];
}

/** A paper the user attached to a message, for the agent to read. */
export type AgentReference =
  { kind: 'paper'; ref: PaperRef; title: string } | { kind: 'pdf'; path: string; title: string };

/** What the user is looking at when they send a message, and the papers they attached. */
export interface AgentContext {
  activeFile?: string | null;
  references?: AgentReference[];
}

/** Commands the composer takes. */
export const SLASH_COMMANDS: { name: string; detail: string }[] = [
  { name: '/new', detail: 'Start a new conversation' },
  { name: '/handoff', detail: 'Start a new conversation that carries the work over' },
  { name: '/compact', detail: 'Shrink this conversation to a summary' },
  { name: '/context', detail: 'Show how full the context is' },
];

/** "/clear" is the name other tools use for /new. */
export function slashCommand(text: string): 'new' | 'handoff' | 'compact' | 'context' | null {
  const word = text.trim().toLowerCase();
  if (word === '/new' || word === '/clear') return 'new';
  if (word === '/handoff') return 'handoff';
  if (word === '/compact') return 'compact';
  if (word === '/context') return 'context';
  return null;
}

/** "25.9k", "200k", "1.05M". */
export function tokenCount(tokens: number): string {
  if (tokens < 1000) return String(Math.round(tokens));
  if (tokens < 1_000_000) {
    const thousands = tokens / 1000;
    return `${thousands < 100 ? Number(thousands.toFixed(1)) : Math.round(thousands)}k`;
  }
  return `${Number((tokens / 1_000_000).toFixed(2))}M`;
}

/** "25.9k of 200k tokens (13%)". */
export function contextLine(size: ContextSize): string {
  if (!size.window) return `${tokenCount(size.tokens)} tokens`;
  const percent = Math.round((size.tokens / size.window) * 100);
  return `${tokenCount(size.tokens)} of ${tokenCount(size.window)} tokens (${percent}%)`;
}
