import type { AgentContext, AgentState, AgentUpdate } from './agent';
import type { EngineCallResult, EngineStatus } from './engine';
import type { ModelInfo } from './models';
import type { RunChunk, RunEntry } from './runs';
import type { SecretKey, Settings } from './settings';
import type { TargetsResult } from './targets';

/**
 * The contract between the main process and the renderer. Every request channel the
 * renderer may call is listed in `IpcRequests`, and every event the main process may
 * push is listed in `IpcEvents`. The preload script only forwards channels named here.
 */

export type Platform = 'darwin' | 'win32' | 'linux';

/** A file for `fs:writeFiles`: text, or raw bytes such as weights. */
export interface WrittenFile {
  path: string;
  text?: string;
  bytes?: Uint8Array;
}

export interface AppInfo {
  version: string;
  platform: Platform;
  versions: { electron: string; chrome: string; node: string };
}

export interface WorkspaceInfo {
  root: string;
  name: string;
}

export interface ProjectTemplate {
  id: string;
  name: string;
}

export interface DirEntry {
  name: string;
  path: string;
  kind: 'file' | 'directory';
}

export interface FileContent {
  path: string;
  text: string;
  size: number;
  mtimeMs: number;
}

export interface MessageBoxSpec {
  message: string;
  detail?: string;
  buttons: string[];
  defaultId: number;
  cancelId: number;
}

export interface MenuItemSpec {
  id: string;
  label: string;
  enabled?: boolean;
  accelerator?: string;
}

/** A separator between groups of menu items. */
export const MENU_SEPARATOR = '-';

export interface IpcRequests {
  'app:info': { args: []; result: AppInfo };
  'workspace:current': { args: []; result: WorkspaceInfo | null };
  'workspace:recent': { args: []; result: string[] };
  /** Opens a folder picker when no path is given; a given path must be a recent workspace. */
  'workspace:open': { args: [path?: string]; result: WorkspaceInfo | null };
  'workspace:close': { args: []; result: void };
  'fs:list': { args: [dir: string]; result: DirEntry[] };
  'fs:read': { args: [path: string]; result: FileContent };
  /** A file's bytes, such as a PDF to show. Only inside the workspace. */
  'fs:readBytes': { args: [path: string]; result: Uint8Array };
  'fs:write': { args: [path: string, text: string]; result: { mtimeMs: number } };
  /** Writes files inside the workspace, making folders as needed. Never overwrites. */
  'fs:writeFiles': { args: [files: WrittenFile[]]; result: void };
  'fs:create': { args: [path: string, kind: 'file' | 'directory']; result: void };
  'fs:rename': { args: [from: string, to: string]; result: void };
  'fs:trash': { args: [path: string]; result: void };
  'shell:reveal': { args: [path: string]; result: void };
  'clipboard:write': { args: [text: string]; result: void };
  'menu:context': {
    args: [items: (MenuItemSpec | typeof MENU_SEPARATOR)[]];
    result: string | null;
  };
  /** Shows a native message box and resolves with the index of the chosen button. */
  'dialog:message': { args: [spec: MessageBoxSpec]; result: number };
  'dialog:openFile': { args: [title: string]; result: string | null };
  'settings:all': { args: []; result: Settings };
  'settings:set': { args: [key: string, value: unknown]; result: Settings };
  /** Reports which secrets are stored. The values themselves stay in the main process. */
  'secrets:status': { args: []; result: Record<SecretKey, boolean> };
  'secrets:set': { args: [key: string, value: string | null]; result: void };
  'engine:status': { args: []; result: EngineStatus };
  'engine:call': {
    args: [method: string, params: Record<string, unknown>];
    result: EngineCallResult;
  };
  'engine:restart': { args: []; result: EngineStatus };
  'engine:stop': { args: []; result: void };
  'engine:install': { args: [packages: string[]]; result: boolean };
  'output:history': { args: []; result: string[] };
  'models:inspect': { args: [source: string]; result: ModelInfo };
  'models:open': { args: []; result: string | null };
  'models:recent': { args: []; result: string[] };
  'models:scan': {
    args: [];
    result: { workspace: string[]; cache: { repo: string; path: string }[] };
  };
  'datasets:open': { args: [kind: 'file' | 'folder']; result: string | null };
  'datasets:recent': { args: []; result: string[] };
  'datasets:scan': { args: []; result: string[] };
  'runs:scan': { args: []; result: RunEntry[] };
  'runs:read': { args: [path: string, offset: number]; result: RunChunk };
  'engine:interpreter': { args: []; result: { path: string; version: string } | null };
  'terminal:create': { args: [cols: number, rows: number]; result: { id: number; shell: string } };
  'terminal:write': { args: [id: number, data: string]; result: void };
  'terminal:resize': { args: [id: number, cols: number, rows: number]; result: void };
  'terminal:kill': { args: [id: number]; result: void };
  'agent:state': { args: []; result: AgentState };
  'agent:send': { args: [text: string, context: AgentContext]; result: void };
  'agent:approve': { args: [id: string, allow: boolean]; result: void };
  'agent:stop': { args: []; result: void };
  'agent:reset': { args: []; result: void };
  'targets:list': { args: []; result: TargetsResult };
  'targets:create': { args: []; result: string };
  'templates:list': { args: []; result: ProjectTemplate[] };
  'templates:create': { args: [id: string]; result: { root: string; open: string | null } | null };
}

export interface IpcEvents {
  'settings:changed': { payload: Settings };
  'workspace:changed': { payload: WorkspaceInfo | null };
  'fs:changed': { payload: { paths: string[] } };
  'engine:status': { payload: EngineStatus };
  'engine:notification': { payload: { method: string; params: unknown } };
  'output:append': { payload: { lines: string[] } };
  'terminal:data': { payload: { id: number; data: string } };
  'terminal:exit': { payload: { id: number; exitCode: number } };
  'agent:update': { payload: AgentUpdate };
}

export type RequestChannel = keyof IpcRequests;
export type EventChannel = keyof IpcEvents;

// Records rather than arrays so the compiler reports a channel that is missing here.
const REQUESTS: Record<RequestChannel, true> = {
  'app:info': true,
  'workspace:current': true,
  'workspace:recent': true,
  'workspace:open': true,
  'workspace:close': true,
  'fs:list': true,
  'fs:read': true,
  'fs:readBytes': true,
  'fs:write': true,
  'fs:writeFiles': true,
  'fs:create': true,
  'fs:rename': true,
  'fs:trash': true,
  'shell:reveal': true,
  'clipboard:write': true,
  'menu:context': true,
  'dialog:message': true,
  'dialog:openFile': true,
  'settings:all': true,
  'settings:set': true,
  'secrets:status': true,
  'secrets:set': true,
  'engine:status': true,
  'engine:call': true,
  'engine:restart': true,
  'engine:stop': true,
  'engine:install': true,
  'output:history': true,
  'models:inspect': true,
  'models:open': true,
  'models:recent': true,
  'models:scan': true,
  'datasets:open': true,
  'datasets:recent': true,
  'datasets:scan': true,
  'runs:scan': true,
  'runs:read': true,
  'engine:interpreter': true,
  'terminal:create': true,
  'terminal:write': true,
  'terminal:resize': true,
  'terminal:kill': true,
  'agent:state': true,
  'agent:send': true,
  'agent:approve': true,
  'agent:stop': true,
  'agent:reset': true,
  'targets:list': true,
  'targets:create': true,
  'templates:list': true,
  'templates:create': true,
};

const EVENTS: Record<EventChannel, true> = {
  'settings:changed': true,
  'workspace:changed': true,
  'fs:changed': true,
  'engine:status': true,
  'engine:notification': true,
  'output:append': true,
  'terminal:data': true,
  'terminal:exit': true,
  'agent:update': true,
};

export const REQUEST_CHANNELS = Object.keys(REQUESTS) as RequestChannel[];
export const EVENT_CHANNELS = Object.keys(EVENTS) as EventChannel[];

export interface TrainLossBridge {
  platform: Platform;
  invoke<C extends RequestChannel>(
    channel: C,
    ...args: IpcRequests[C]['args']
  ): Promise<IpcRequests[C]['result']>;
  on<C extends EventChannel>(
    channel: C,
    listener: (payload: IpcEvents[C]['payload']) => void,
  ): () => void;
}
