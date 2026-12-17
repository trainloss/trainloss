/** Used when the Model setting is empty and the provider is Anthropic. */
export const DEFAULT_ANTHROPIC_MODEL = 'claude-opus-5-5';

/**
 * The agent's conversation as the renderer shows it. The main process owns the
 * conversation and sends each changed item; the renderer replaces items by id.
 */

export type ToolStatus =
  /** Waiting for the user to allow or deny it. */
  'approval' | 'running' | 'done' | 'error' | 'denied';

export type AgentItem =
  | { kind: 'user'; id: string; text: string }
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
    };

export interface AgentState {
  items: AgentItem[];
  running: boolean;
}

export interface AgentUpdate {
  /** Items to add or replace, by id. */
  items?: AgentItem[];
  running?: boolean;
  /** True when the conversation was cleared before these items. */
  reset?: boolean;
}

/** What the user is looking at when they send a message. */
export interface AgentContext {
  activeFile?: string | null;
}
