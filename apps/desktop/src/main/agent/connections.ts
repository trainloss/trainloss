import { randomUUID } from 'node:crypto';
import { mkdir, readFile, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { app, shell } from 'electron';
import {
  connectionSecretKey,
  SERVICES,
  type Connection,
  type ConnectionChanges,
  type ConnectionService,
  type ConnectionsState,
  type ConnectionUsage,
  type ModelChoice,
  type NewConnection,
  type SignIn,
} from '@shared/connections';
import { broadcast } from '../broadcast';
import { JsonStore } from '../json-store';
import { hasSecret, readSecret, setSecret } from '../secrets';
import { claudeModels, claudeStatus } from './claude-code';
import { cliEnv, findProgram, forgetProgram, runProgram, type Program } from './cli';
import {
  codexAccount,
  codexLogin,
  codexModels,
  codexUsage,
  startCodex,
  type CodexServer,
} from './codex';
import { plainText, runInPty, urlsIn, type PtyRun } from './pty-run';

/** What is saved for a connection. Status is worked out again each launch. */
interface StoredConnection {
  id: string;
  service: ConnectionService;
  label: string;
  account: string | null;
  baseUrl: string;
  model: string;
  contextWindow: number | null;
  shared: boolean;
  createdAt: string;
  /** Signed in when last checked, so the list does not flash "signed out" on launch. */
  signedIn: boolean;
}

interface StoredState {
  connections: StoredConnection[];
  defaultId: string | null;
  /** The single provider and key from before connections were moved in. */
  migrated: boolean;
}

const store = new JsonStore<StoredState>('connections', {
  connections: [],
  defaultId: null,
  migrated: false,
});

const SERVICE_IDS = Object.keys(SERVICES) as ConnectionService[];
/** Per service, so the list stays readable. */
const LIMIT = 10;

const status = new Map<string, { status: Connection['status']; detail: string | null }>();
const keys = new Map<string, boolean>();

function folderOf(id: string): string {
  return join(app.getPath('userData'), 'connections', id);
}

/** The folder a subscription's CLI keeps its sign-in in; null for the CLI's own. */
export function homeOf(connection: Pick<Connection, 'id' | 'shared'>): string | null {
  return connection.shared ? null : folderOf(connection.id);
}

function toConnection(stored: StoredConnection): Connection {
  const known = status.get(stored.id);
  const info = SERVICES[stored.service];
  const hasKey = keys.get(stored.id) ?? false;
  let fallback: Connection['status'];
  if (info.kind === 'subscription') fallback = stored.signedIn ? 'ready' : 'signed-out';
  else if (info.kind === 'api-key') fallback = hasKey ? 'ready' : 'signed-out';
  else fallback = stored.baseUrl ? 'ready' : 'signed-out';
  return {
    id: stored.id,
    service: stored.service,
    label: stored.label,
    account: stored.account,
    baseUrl: stored.baseUrl,
    model: stored.model,
    contextWindow: stored.contextWindow,
    shared: stored.shared,
    createdAt: stored.createdAt,
    hasKey,
    status: known?.status ?? fallback,
    detail: known?.detail ?? null,
  };
}

/** Keys and settings from before connections, read once and moved in. */
async function migrate(state: StoredState): Promise<StoredState> {
  if (state.migrated) return state;
  let legacy: Record<string, unknown>;
  try {
    legacy = JSON.parse(
      await readFile(join(app.getPath('userData'), 'settings.json'), 'utf8'),
    ) as Record<string, unknown>;
  } catch {
    legacy = {};
  }
  const provider =
    typeof legacy['agent.provider'] === 'string' ? legacy['agent.provider'] : 'anthropic';
  const model = typeof legacy['agent.model'] === 'string' ? legacy['agent.model'] : '';
  const baseUrl = typeof legacy['agent.baseUrl'] === 'string' ? legacy['agent.baseUrl'] : '';
  const connections = [...state.connections];
  let defaultId = state.defaultId;
  const services: [string, ConnectionService][] = [
    ['anthropic', 'anthropic'],
    ['openai', 'openai'],
    ['google', 'google'],
    ['openai-compatible', 'endpoint'],
  ];
  for (const [old, service] of services) {
    const key = await readSecret(`agent.apiKey.${old}`);
    const isCurrent = provider === old;
    const endpoint = service === 'endpoint' && isCurrent && baseUrl;
    if (!key && !endpoint) continue;
    const id = randomUUID();
    connections.push({
      id,
      service,
      label: SERVICES[service].name,
      account: null,
      baseUrl: service === 'endpoint' ? baseUrl : '',
      model: isCurrent ? model : '',
      contextWindow: null,
      shared: false,
      createdAt: new Date().toISOString(),
      signedIn: false,
    });
    if (key) {
      await setSecret(connectionSecretKey(id), key);
      await setSecret(`agent.apiKey.${old}`, null);
    }
    if (isCurrent || !defaultId) defaultId = id;
  }
  return { connections, defaultId, migrated: true };
}

let loaded: Promise<StoredState> | null = null;

async function read(): Promise<StoredState> {
  loaded ??= (async () => {
    const state = await migrate(await store.read());
    await store.write(state);
    for (const connection of state.connections) {
      keys.set(connection.id, await hasSecret(connectionSecretKey(connection.id)));
    }
    return state;
  })();
  await loaded;
  return store.read();
}

async function write(change: (state: StoredState) => StoredState): Promise<void> {
  await read();
  await store.update(change);
  announce();
}

export async function connectionsState(): Promise<ConnectionsState> {
  const state = await read();
  const defaultId = state.connections.some((entry) => entry.id === state.defaultId)
    ? state.defaultId
    : (state.connections[0]?.id ?? null);
  return { connections: state.connections.map(toConnection), defaultId };
}

function announce(): void {
  void connectionsState().then((state) => broadcast('connections:changed', state));
}

export async function getConnection(id: string | null): Promise<Connection | null> {
  const state = await connectionsState();
  const wanted = id ?? state.defaultId;
  return state.connections.find((entry) => entry.id === wanted) ?? null;
}

export async function defaultConnection(): Promise<Connection | null> {
  return getConnection(null);
}

function setStatus(id: string, next: Connection['status'], detail: string | null = null): void {
  status.set(id, { status: next, detail });
  announce();
}

async function stored(id: string): Promise<StoredConnection> {
  const entry = (await read()).connections.find((candidate) => candidate.id === id);
  if (!entry) throw new Error('That connection no longer exists');
  return entry;
}

function cleanUrl(value: string): string {
  const trimmed = value.trim();
  if (!trimmed) return '';
  let url: URL;
  try {
    url = new URL(trimmed);
  } catch {
    throw new Error('The base URL is not a valid address');
  }
  if (url.protocol !== 'http:' && url.protocol !== 'https:')
    throw new Error('The base URL must start with http or https');
  return trimmed.replace(/\/+$/, '');
}

function cleanWindow(value: number | null | undefined): number | null {
  if (value === null || value === undefined) return null;
  if (!Number.isFinite(value) || value < 1000 || value > 100_000_000) {
    throw new Error('The context window must be between 1,000 and 100,000,000 tokens');
  }
  return Math.round(value);
}

export async function addConnection(input: NewConnection): Promise<Connection> {
  if (!SERVICE_IDS.includes(input.service)) throw new Error('Unknown service');
  const state = await read();
  const info = SERVICES[input.service];
  if (state.connections.filter((entry) => entry.service === input.service).length >= LIMIT) {
    throw new Error(`Up to ${LIMIT} ${info.name} connections can be added`);
  }
  const shared = info.kind === 'subscription' && input.shared === true;
  if (
    shared &&
    state.connections.some((entry) => entry.service === input.service && entry.shared)
  ) {
    throw new Error(`The ${info.cli!.name} sign-in on this computer is already connected`);
  }
  const id = randomUUID();
  const entry: StoredConnection = {
    id,
    service: input.service,
    label: input.label.trim().slice(0, 60) || info.name,
    account: null,
    baseUrl: info.kind === 'endpoint' ? cleanUrl(input.baseUrl ?? '') : '',
    model: (input.model ?? '').trim(),
    contextWindow: cleanWindow(input.contextWindow),
    shared,
    createdAt: new Date().toISOString(),
    signedIn: false,
  };
  if (info.kind === 'endpoint' && !entry.baseUrl) throw new Error('Enter the server’s base URL');
  if (info.kind === 'api-key' && !input.key?.trim()) throw new Error('Enter the API key');
  if (input.key?.trim()) {
    await setSecret(connectionSecretKey(id), input.key.trim());
    keys.set(id, true);
  }
  if (info.kind === 'subscription' && !shared) await mkdir(folderOf(id), { recursive: true });
  await write((current) => ({
    ...current,
    connections: [...current.connections, entry],
    defaultId: current.connections.length ? current.defaultId : id,
  }));
  if (info.kind === 'subscription') await refreshConnection(id);
  return (await getConnection(id))!;
}

export async function updateConnection(
  id: string,
  changes: ConnectionChanges,
): Promise<Connection> {
  const entry = await stored(id);
  const next: StoredConnection = { ...entry };
  if (changes.label !== undefined)
    next.label = changes.label.trim().slice(0, 60) || SERVICES[entry.service].name;
  if (changes.model !== undefined) next.model = changes.model.trim();
  if (changes.baseUrl !== undefined && SERVICES[entry.service].kind === 'endpoint') {
    next.baseUrl = cleanUrl(changes.baseUrl);
    if (!next.baseUrl) throw new Error('Enter the server’s base URL');
  }
  if (changes.contextWindow !== undefined) next.contextWindow = cleanWindow(changes.contextWindow);
  if (changes.key !== undefined) {
    await setSecret(connectionSecretKey(id), changes.key);
    keys.set(id, Boolean(changes.key?.trim()));
    status.delete(id);
  }
  await write((current) => ({
    ...current,
    connections: current.connections.map((candidate) => (candidate.id === id ? next : candidate)),
  }));
  models.delete(id);
  return (await getConnection(id))!;
}

export async function removeConnection(id: string): Promise<void> {
  const entry = await stored(id);
  cancelSignIn(id);
  await setSecret(connectionSecretKey(id), null);
  keys.delete(id);
  status.delete(id);
  models.delete(id);
  // Only a folder of TrainLoss's own: a shared connection's is the CLI's, and stays.
  if (!entry.shared) await rm(folderOf(id), { recursive: true, force: true });
  await write((current) => {
    const connections = current.connections.filter((candidate) => candidate.id !== id);
    return {
      ...current,
      connections,
      defaultId: current.defaultId === id ? (connections[0]?.id ?? null) : current.defaultId,
    };
  });
}

export async function setDefaultConnection(id: string): Promise<void> {
  await stored(id);
  await write((current) => ({ ...current, defaultId: id }));
}

/** The program and environment a subscription's CLI runs with. */
export async function cliFor(
  connection: Connection,
): Promise<{ program: Program; env: NodeJS.ProcessEnv } | null> {
  const info = SERVICES[connection.service];
  if (!info.cli) return null;
  const program = await findProgram(info.cli.command);
  if (!program) return null;
  const home = homeOf(connection);
  if (connection.service === 'claude-code') {
    return {
      program,
      env: cliEnv({
        CLAUDE_CONFIG_DIR: home ?? process.env['CLAUDE_CONFIG_DIR'],
        // A key in the environment would bill the API instead of the plan.
        ANTHROPIC_API_KEY: undefined,
        ANTHROPIC_AUTH_TOKEN: undefined,
        ANTHROPIC_BASE_URL: undefined,
      }),
    };
  }
  return {
    program,
    env: cliEnv({
      CODEX_HOME: home ?? process.env['CODEX_HOME'],
      OPENAI_API_KEY: undefined,
      CODEX_API_KEY: undefined,
    }),
  };
}

/** A key for API connections and endpoints; endpoints may have none. */
export async function keyFor(connection: Connection): Promise<string | null> {
  return readSecret(connectionSecretKey(connection.id));
}

async function withCodex<T>(
  connection: Connection,
  work: (server: CodexServer) => Promise<T>,
): Promise<T> {
  const cli = await cliFor(connection);
  if (!cli) throw new Error('Codex is not installed on this computer');
  const server = await startCodex(cli.program, cli.env, homeOf(connection) ?? app.getPath('home'));
  try {
    return await work(server);
  } finally {
    server.close();
  }
}

async function saveAccount(id: string, signedIn: boolean, account: string | null): Promise<void> {
  await write((current) => ({
    ...current,
    connections: current.connections.map((candidate) =>
      candidate.id === id
        ? { ...candidate, signedIn, account: signedIn ? account : null }
        : candidate,
    ),
  }));
}

/** Checks one connection again: whether its CLI is there and who is signed in. */
export async function refreshConnection(id: string): Promise<void> {
  const connection = await getConnection(id);
  if (!connection) return;
  const info = SERVICES[connection.service];
  if (info.kind !== 'subscription') {
    keys.set(id, await hasSecret(connectionSecretKey(id)));
    status.delete(id);
    announce();
    return;
  }
  if (signIns.has(id)) return;
  forgetProgram(info.cli!.command);
  const cli = await cliFor(connection);
  if (!cli) {
    setStatus(id, 'missing-cli', `${info.cli!.name} is not installed on this computer`);
    return;
  }
  try {
    const result =
      connection.service === 'claude-code'
        ? await claudeStatus(cli.program, cli.env)
        : await withCodex(connection, codexAccount);
    await saveAccount(id, result.signedIn, result.account);
    setStatus(id, result.signedIn ? 'ready' : 'signed-out');
  } catch (error) {
    setStatus(id, 'error', (error as Error).message);
  }
}

export async function refreshConnections(): Promise<ConnectionsState> {
  const state = await read();
  await Promise.all(state.connections.map((entry) => refreshConnection(entry.id)));
  return connectionsState();
}

/** The person's own CLI install and whether it is signed in, for the Add form. */
export async function cliInfo(): Promise<
  Record<'claude-code' | 'codex', { installed: boolean; version: string | null }>
> {
  const result = {} as Record<
    'claude-code' | 'codex',
    { installed: boolean; version: string | null }
  >;
  for (const service of ['claude-code', 'codex'] as const) {
    const command = SERVICES[service].cli!.command;
    forgetProgram(command);
    const program = await findProgram(command);
    if (!program) {
      result[service] = { installed: false, version: null };
      continue;
    }
    const version = await runProgram(program, ['--version'], { timeout: 15_000 });
    const match = /\d+\.\d+\.\d+/.exec(version.out);
    result[service] = { installed: true, version: match ? match[0] : null };
  }
  return result;
}

// Sign-ins in progress.

interface ActiveSignIn {
  state: SignIn;
  cancel(): void;
  code?(text: string): void;
}

const signIns = new Map<string, ActiveSignIn>();

function signInUpdate(id: string, change: Partial<SignIn>): void {
  const active = signIns.get(id);
  if (!active) return;
  active.state = { ...active.state, ...change };
  broadcast('connections:signIn', active.state);
}

function endSignIn(id: string): void {
  signIns.delete(id);
  broadcast('connections:signIn', {
    connectionId: id,
    url: null,
    code: null,
    wantsCode: false,
    output: '',
    done: true,
  });
}

/** Opens a sign-in page in the person's browser. Only pages of the services' own sign-in. */
async function openPage(url: string): Promise<void> {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return;
  }
  const allowed = /(^|\.)(claude\.ai|claude\.com|anthropic\.com|openai\.com|chatgpt\.com)$/;
  if (parsed.protocol === 'https:' && allowed.test(parsed.hostname)) await shell.openExternal(url);
}

/** Starts signing a subscription in. Progress arrives as `connections:signIn` events. */
export async function signIn(id: string): Promise<void> {
  const connection = await getConnection(id);
  if (!connection) throw new Error('That connection no longer exists');
  if (SERVICES[connection.service].kind !== 'subscription')
    throw new Error('Only subscriptions sign in');
  cancelSignIn(id);
  const cli = await cliFor(connection);
  if (!cli) {
    setStatus(
      id,
      'missing-cli',
      `${SERVICES[connection.service].cli!.name} is not installed on this computer`,
    );
    throw new Error(`${SERVICES[connection.service].cli!.name} is not installed on this computer`);
  }
  const home = homeOf(connection);
  if (home) await mkdir(home, { recursive: true });
  setStatus(id, 'signing-in', 'Finish signing in in your browser');
  const state: SignIn = { connectionId: id, url: null, code: null, wantsCode: false, output: '' };

  if (connection.service === 'claude-code') {
    let output = '';
    const run: PtyRun = runInPty(cli.program, ['auth', 'login', '--claudeai'], {
      env: cli.env,
      cwd: home ?? app.getPath('home'),
      onData: (data) => {
        output = (output + data).slice(-20_000);
        const text = plainText(output);
        const url = urlsIn(output).find((entry) => /oauth|authorize|login/i.test(entry)) ?? null;
        signInUpdate(id, {
          url,
          wantsCode: /paste.{0,40}code|code.{0,20}here|enter.{0,20}code/i.test(text.slice(-400)),
          output: text.slice(-4000),
        });
      },
    });
    signIns.set(id, {
      state,
      cancel: () => run.kill(),
      code: (text) => run.write(`${text.trim()}\r`),
    });
    broadcast('connections:signIn', state);
    void run.exit.then(async (code) => {
      const active = signIns.get(id);
      endSignIn(id);
      if (!active) return;
      status.delete(id);
      await refreshConnection(id);
      const now = await getConnection(id);
      if (code !== 0 && now?.status !== 'ready') {
        setStatus(id, 'signed-out', lastLine(active.state.output) || 'The sign-in did not finish');
      }
    });
    return;
  }

  // ChatGPT: Codex runs the sign-in's local redirect itself and says when it is done.
  let server: CodexServer;
  try {
    server = await startCodex(cli.program, cli.env, home ?? app.getPath('home'));
  } catch (error) {
    setStatus(id, 'error', (error as Error).message);
    throw error;
  }
  signIns.set(id, { state, cancel: () => server.close() });
  try {
    const login = await codexLogin(server);
    signInUpdate(id, { url: login.url });
    broadcast('connections:signIn', signIns.get(id)!.state);
    await openPage(login.url);
    void login.done.then(async (result) => {
      server.close();
      const active = signIns.get(id);
      endSignIn(id);
      if (!active) return;
      status.delete(id);
      await refreshConnection(id);
      if (!result.ok) setStatus(id, 'signed-out', result.error ?? 'The sign-in did not finish');
    });
  } catch (error) {
    server.close();
    endSignIn(id);
    setStatus(id, 'error', (error as Error).message);
    throw error;
  }
}

function lastLine(text: string): string {
  return (
    text
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean)
      .pop() ?? ''
  ).slice(0, 300);
}

export function signInCode(id: string, code: string): void {
  if (typeof code !== 'string' || !code.trim()) return;
  signIns.get(id)?.code?.(code);
}

export function cancelSignIn(id: string): void {
  const active = signIns.get(id);
  if (!active) return;
  signIns.delete(id);
  active.cancel();
  endSignIn(id);
  status.delete(id);
  announce();
}

export async function openSignInPage(id: string): Promise<void> {
  const url = signIns.get(id)?.state.url;
  if (url) await openPage(url);
}

export async function signOut(id: string): Promise<void> {
  const connection = await getConnection(id);
  if (!connection) return;
  if (connection.shared) {
    throw new Error('This connection uses the sign-in on this computer. Remove it instead.');
  }
  const cli = await cliFor(connection);
  if (cli) {
    if (connection.service === 'claude-code') {
      await runProgram(cli.program, ['auth', 'logout'], { env: cli.env, timeout: 30_000 });
    } else {
      await withCodex(connection, (server) => server.request('account/logout', {})).catch(
        () => undefined,
      );
    }
  }
  await saveAccount(id, false, null);
  setStatus(id, 'signed-out');
}

// Models and usage.

const models = new Map<string, { at: number; list: ModelChoice[]; windows: Map<string, number> }>();
const MODELS_FOR_MS = 10 * 60_000;

/** The models a connection offers, newest first where the service orders them. */
export async function connectionModels(id: string, fresh = false): Promise<ModelChoice[]> {
  const cached = models.get(id);
  if (cached && !fresh && Date.now() - cached.at < MODELS_FOR_MS) return cached.list;
  const connection = await getConnection(id);
  if (!connection) return [];
  const windows = new Map<string, number>();
  let list: ModelChoice[] = [];
  if (connection.service === 'claude-code') {
    const cli = await cliFor(connection);
    if (cli)
      list = await claudeModels(cli.program, cli.env, homeOf(connection) ?? app.getPath('home'));
  } else if (connection.service === 'codex') {
    list = await withCodex(connection, codexModels);
  } else if (connection.service === 'anthropic') {
    const key = await keyFor(connection);
    if (!key) throw new Error('No API key for this connection');
    const { anthropicModels } = await import('./anthropic');
    const found = await anthropicModels(key, '');
    list = found.map((model) => ({ id: model.id, name: model.name }));
    for (const model of found) if (model.window) windows.set(model.id, model.window);
  } else {
    const key = await keyFor(connection);
    const { openAIModels, GOOGLE_OPENAI_BASE_URL } = await import('./openai');
    const base =
      connection.service === 'google'
        ? GOOGLE_OPENAI_BASE_URL
        : connection.service === 'endpoint'
          ? connection.baseUrl
          : '';
    if (!key && connection.service !== 'endpoint')
      throw new Error('No API key for this connection');
    const ids = await openAIModels(key ?? 'none', base);
    list = ids
      .filter((model) => connection.service !== 'openai' || /^(gpt|o\d|chatgpt|codex)/i.test(model))
      .map((model) => ({ id: model, name: model }));
  }
  models.set(id, { at: Date.now(), list, windows });
  return list;
}

/** A model's context window as the service listed it, when it did. */
export function listedWindow(id: string, model: string): number | null {
  return models.get(id)?.windows.get(model) ?? null;
}

export async function connectionUsage(id: string): Promise<ConnectionUsage> {
  const connection = await getConnection(id);
  if (!connection)
    return { connectionId: id, plan: null, windows: [], error: 'That connection no longer exists' };
  if (connection.service !== 'codex') {
    return { connectionId: id, plan: null, windows: [], error: null };
  }
  try {
    const windows = await withCodex(connection, codexUsage);
    return { connectionId: id, plan: connection.account, windows, error: null };
  } catch (error) {
    return { connectionId: id, plan: null, windows: [], error: (error as Error).message };
  }
}

/** Marks a subscription signed out after a run found its sign-in gone. */
export async function markSignedOut(id: string, detail: string): Promise<void> {
  await saveAccount(id, false, null);
  setStatus(id, 'signed-out', detail);
}

/** Ends sign-ins when the app quits, so no CLI outlives it. */
export function stopSignIns(): void {
  for (const id of [...signIns.keys()]) cancelSignIn(id);
}
