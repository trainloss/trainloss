/**
 * Connections are the accounts and endpoints the agent can run on. A person can add as
 * many as they like, several of one service included: two Claude plans, a work and a
 * personal API key, a local server. Each conversation runs on one connection.
 */

/** How a connection reaches its models. */
export type ConnectionKind =
  /** A Claude or ChatGPT plan, signed in through the official CLI on this computer. */
  | 'subscription'
  /** A provider's API, with a key. */
  | 'api-key'
  /** An OpenAI-compatible server, such as a local one. */
  | 'endpoint';

export type ConnectionService =
  'claude-code' | 'codex' | 'anthropic' | 'openai' | 'google' | 'endpoint';

export interface ServiceInfo {
  kind: ConnectionKind;
  /** The service as a person knows it. */
  name: string;
  /** What signing in or the key gives access to. */
  description: string;
  /** The program a subscription runs through. */
  cli?: { command: string; name: string };
  /** Used when the connection names no model. */
  defaultModel?: string;
}

export const SERVICES: Record<ConnectionService, ServiceInfo> = {
  'claude-code': {
    kind: 'subscription',
    name: 'Claude',
    description: 'A Claude plan, through Claude Code',
    cli: { command: 'claude', name: 'Claude Code' },
    defaultModel: 'default',
  },
  codex: {
    kind: 'subscription',
    name: 'ChatGPT',
    description: 'A ChatGPT plan, through Codex',
    cli: { command: 'codex', name: 'Codex' },
  },
  anthropic: {
    kind: 'api-key',
    name: 'Anthropic API',
    description: 'Claude models, billed to an API key',
    defaultModel: 'claude-opus-5-5',
  },
  openai: {
    kind: 'api-key',
    name: 'OpenAI API',
    description: 'OpenAI models, billed to an API key',
  },
  google: {
    kind: 'api-key',
    name: 'Gemini API',
    description: 'Google Gemini models, billed to an API key',
  },
  endpoint: {
    kind: 'endpoint',
    name: 'OpenAI-compatible server',
    description: 'A local server or another provider that speaks the OpenAI API',
  },
};

export const SERVICE_ORDER: ConnectionService[] = [
  'claude-code',
  'codex',
  'anthropic',
  'openai',
  'google',
  'endpoint',
];

export type ConnectionStatus =
  /** Ready to run. */
  | 'ready'
  /** A subscription that is not signed in, or an API connection without a key. */
  | 'signed-out'
  | 'signing-in'
  /** The program a subscription needs is not installed. */
  | 'missing-cli'
  | 'error';

export interface Connection {
  id: string;
  service: ConnectionService;
  /** The name the person gave it, such as "Work". */
  label: string;
  /** Who is signed in, such as an email and plan, when the service says. */
  account: string | null;
  /** Endpoints: the server's base URL. */
  baseUrl: string;
  /** The model new conversations on this connection use; empty for the service's own. */
  model: string;
  /** Endpoints and API keys: the model's context window in tokens, when the person set it. */
  contextWindow: number | null;
  /** Subscriptions: runs use the sign-in the CLI already has on this computer, in its own
   *  folder, instead of a folder of TrainLoss's. */
  shared: boolean;
  status: ConnectionStatus;
  /** Why the status is what it is, or what a sign-in is waiting for. */
  detail: string | null;
  /** API keys and endpoints: a key is stored. Keys never leave the main process. */
  hasKey: boolean;
  createdAt: string;
}

export interface ConnectionsState {
  connections: Connection[];
  /** The connection new conversations start on. */
  defaultId: string | null;
}

/** A sign-in in progress, for the Connections settings to show. */
export interface SignIn {
  connectionId: string;
  /** The page to finish signing in on. */
  url: string | null;
  /** A code to enter on that page, for sign-ins that use one. */
  code: string | null;
  /** The CLI asks for a code from the page to be pasted back. */
  wantsCode: boolean;
  /** What the CLI printed, for when something goes wrong. */
  output: string;
  /** The sign-in ended, either way. */
  done?: boolean;
}

export interface ModelChoice {
  /** What the service takes, such as claude-opus-5-5 or an alias like "opus". */
  id: string;
  /** How to show it, such as "Opus 5.5". */
  name: string;
  description?: string;
  /** Effort levels the model takes, when the service lists them. */
  efforts?: string[];
}

/** A window of a plan's usage limits, as the service reports it. */
export interface UsageWindow {
  label: string;
  /** 0 to 100. */
  usedPercent: number;
  /** ISO 8601, when the service says. */
  resetsAt: string | null;
}

export interface ConnectionUsage {
  connectionId: string;
  plan: string | null;
  windows: UsageWindow[];
  error: string | null;
}

/** What the Add connection form sends. */
export interface NewConnection {
  service: ConnectionService;
  label: string;
  /** API keys and endpoints. */
  key?: string;
  baseUrl?: string;
  model?: string;
  contextWindow?: number | null;
  /** Subscriptions: use the CLI's own sign-in on this computer. */
  shared?: boolean;
}

export interface ConnectionChanges {
  label?: string;
  model?: string;
  baseUrl?: string;
  contextWindow?: number | null;
  /** A new key; null removes it. */
  key?: string | null;
}

export function serviceOf(connection: Pick<Connection, 'service'>): ServiceInfo {
  return SERVICES[connection.service];
}

/** "Work · Claude", or the service alone when the label says the same. */
export function connectionTitle(connection: Pick<Connection, 'label' | 'service'>): string {
  const name = SERVICES[connection.service].name;
  const label = connection.label.trim();
  return !label || label === name ? name : `${label} · ${name}`;
}

/** The model a connection runs when a conversation names none. */
export function connectionModel(connection: Pick<Connection, 'model' | 'service'>): string {
  return connection.model.trim() || SERVICES[connection.service].defaultModel || '';
}

/** Secrets are stored under this key per connection. */
export function connectionSecretKey(id: string): `connection.${string}` {
  return `connection.${id}`;
}
