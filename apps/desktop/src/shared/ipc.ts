import type {
  AgentChoice,
  AgentContext,
  AgentState,
  AgentUpdate,
  ContextChoice,
  ConversationSummary,
} from './agent';
import type {
  Connection,
  ConnectionChanges,
  ConnectionsState,
  ConnectionUsage,
  ModelChoice,
  NewConnection,
  SignIn,
} from './connections';
import type { CustomModel } from '@trainloss/models';
import type { AppReply, AppRequest } from './app-commands';
import type { EngineCallResult, EngineStatus } from './engine';
import type {
  GitCommitDetail,
  GitDiffFile,
  GitIdentity,
  GitOverview,
  GitResult,
  UncommittedChoice,
} from './git';
import type {
  DatasetDownloadRequest,
  Download,
  HubDatasetDetails,
  HubModelDetails,
  HubPage,
  HubPaperDetails,
  HubQuery,
  HubResult,
  LocalDataset,
  LocalModel,
  RowsRequest,
  SubsetFiles,
  TablePage,
} from './hub';
import type { ModelInfo } from './models';
import type { PaperRef } from './papers';
import type { RunChunk, RunEntry } from './runs';
import type { NamedSecret, Settings } from './settings';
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

/**
 * What a stored pass is filed under: `key` names the model, text and settings, and
 * `files` is a local model's folder, whose files' sizes and times also count.
 */
export interface PassCacheKey {
  key: string;
  files: string | null;
}

/** Where `project:create` wrote a project, and whether it is now the open folder. */
export interface ProjectCreated {
  root: string;
  opened: boolean;
}

export interface AppInfo {
  version: string;
  platform: Platform;
  /** The computer's memory in bytes. */
  memory: number;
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
  /** A link. Changes to what it leads to are reported under that path, not this one. */
  link?: true;
}

/** How a text file is stored. A file is written back the way it was read. */
export type TextEncoding = 'utf-8' | 'utf-8-bom' | 'utf-16le' | 'utf-16be' | 'windows-1252';

export interface FileContent {
  path: string;
  text: string;
  encoding: TextEncoding;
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
  /** Shown with a check mark. */
  checked?: boolean;
  /** Items in a submenu; the item itself is then not chosen. */
  submenu?: (MenuItemSpec | typeof MENU_SEPARATOR)[];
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
  /** Whether each path is still there. */
  'fs:exists': { args: [paths: string[]]; result: boolean[] };
  /**
   * Writes text in `encoding`, or in UTF-8 when it has a character with no place there.
   * Resolves with the one used.
   */
  'fs:write': {
    args: [path: string, text: string, encoding: TextEncoding];
    result: { mtimeMs: number; encoding: TextEncoding };
  };
  /** Writes files inside the workspace, making folders as needed. Never overwrites. */
  'fs:writeFiles': { args: [files: WrittenFile[]]; result: void };
  'fs:create': { args: [path: string, kind: 'file' | 'directory']; result: void };
  'fs:rename': { args: [from: string, to: string]; result: void };
  'fs:trash': { args: [path: string]; result: void };
  /** Names of the open files with unsaved changes, sent whenever they change. */
  'files:unsaved': { args: [names: string[]]; result: void };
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
  'secrets:status': { args: []; result: Record<NamedSecret, boolean> };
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
  /** The model entries made from papers. */
  'models:custom': { args: []; result: CustomModel[] };
  'models:customDelete': { args: [id: string]; result: boolean };
  /** A paper's PDF, downloaded from its open copy the first time. */
  'papers:read': { args: [ref: PaperRef]; result: Uint8Array };
  /** The window's answer to an `app:command`. */
  'app:reply': { args: [reply: AppReply]; result: void };
  'models:open': { args: []; result: string | null };
  'models:recent': { args: []; result: string[] };
  'models:scan': {
    args: [];
    result: { workspace: string[]; cache: { repo: string; path: string }[] };
  };
  /** Every model on this computer, with what its files say about it. */
  'models:library': { args: []; result: LocalModel[] };
  'datasets:open': { args: [kind: 'file' | 'folder']; result: string | null };
  'datasets:recent': { args: []; result: string[] };
  'datasets:scan': { args: []; result: string[] };
  /** Every dataset on this computer, with its size. */
  'datasets:library': { args: []; result: LocalDataset[] };
  /** A page of models, datasets or papers on the Hugging Face Hub; `cursor` is a page's `next`. */
  'hub:search': { args: [query: HubQuery, cursor: string | null]; result: HubResult<HubPage> };
  'hub:model': { args: [id: string]; result: HubResult<HubModelDetails> };
  'hub:dataset': { args: [id: string]; result: HubResult<HubDatasetDetails> };
  'hub:paper': { args: [id: string]; result: HubResult<HubPaperDetails> };
  /** A repository's README as Markdown, or null when it has none. */
  'hub:card': {
    args: [kind: 'model' | 'dataset', id: string, revision: string];
    result: HubResult<string | null>;
  };
  'hub:rows': { args: [request: RowsRequest]; result: HubResult<TablePage> };
  /** A picture from a dataset's row, which only the main process may fetch. */
  'hub:picture': { args: [address: string]; result: HubResult<Uint8Array> };
  /** The files a download of a dataset's subset can take. */
  'hub:files': { args: [dataset: string, subset: string]; result: HubResult<SubsetFiles> };
  'hub:downloads': { args: []; result: Download[] };
  'hub:downloadModel': { args: [id: string]; result: Download };
  /** Starts downloading part of a dataset; null when the user chose no folder for it. */
  'hub:downloadDataset': { args: [request: DatasetDownloadRequest]; result: Download | null };
  'hub:retry': { args: [id: string]; result: void };
  /** Stops a download and removes what arrived, or takes a finished one off the list. */
  'hub:cancel': { args: [id: string]; result: void };
  /**
   * Moves a downloaded model, named by its repository, or a downloaded dataset, named by its
   * folder, to the system's trash.
   */
  'hub:remove': { args: [kind: 'model' | 'dataset', id: string]; result: void };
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
  /** The next message starts a new conversation with nothing carried over. */
  'agent:new': { args: []; result: void };
  /** A new conversation that starts from a handoff of this one. */
  'agent:handoff': { args: []; result: void };
  /** What to do with a message waiting at the Ask threshold. */
  'agent:choose': { args: [choice: ContextChoice]; result: void };
  'agent:conversations': { args: []; result: ConversationSummary[] };
  'agent:open': { args: [id: string]; result: void };
  'agent:remove': { args: [id: string]; result: void };
  'agent:choice': { args: [choice: AgentChoice]; result: void };
  'connections:state': { args: []; result: ConnectionsState };
  /** Checks every connection again: CLIs installed, who is signed in. */
  'connections:refresh': { args: []; result: ConnectionsState };
  'connections:add': { args: [input: NewConnection]; result: Connection };
  'connections:update': { args: [id: string, changes: ConnectionChanges]; result: Connection };
  'connections:remove': { args: [id: string]; result: void };
  'connections:default': { args: [id: string]; result: void };
  'connections:signIn': { args: [id: string]; result: void };
  'connections:signInCode': { args: [id: string, code: string]; result: void };
  'connections:cancelSignIn': { args: [id: string]; result: void };
  'connections:openSignIn': { args: [id: string]; result: void };
  'connections:signOut': { args: [id: string]; result: void };
  'connections:models': { args: [id: string, fresh: boolean]; result: ModelChoice[] };
  'connections:usage': { args: [id: string]; result: ConnectionUsage };
  /** Whether Claude Code and Codex are installed here, and their versions. */
  'connections:cli': {
    args: [];
    result: Record<'claude-code' | 'codex', { installed: boolean; version: string | null }>;
  };
  'git:overview': { args: []; result: GitOverview };
  'git:init': { args: []; result: GitResult };
  'git:stage': { args: [paths: string[]]; result: GitResult };
  'git:unstage': { args: [paths: string[]]; result: GitResult };
  'git:discard': { args: [paths: string[]]; result: GitResult };
  /** Commits what is staged, or everything when nothing is. */
  'git:commit': { args: [message: string, amend: boolean]; result: GitResult };
  /** Undoes the newest commit, keeping its changes staged. */
  'git:uncommit': { args: []; result: GitResult };
  'git:reword': { args: [sha: string, message: string]; result: GitResult };
  /** Folds the newest `count` unpushed commits into one. */
  'git:squash': { args: [count: number, message: string]; result: GitResult };
  'git:fetch': { args: []; result: GitResult };
  /** `choice` answers the uncommitted-changes question; null follows Settings. */
  'git:pull': { args: [choice: UncommittedChoice | null, message: string]; result: GitResult };
  'git:push': { args: []; result: GitResult };
  'git:switch': { args: [branch: string, remote: boolean]; result: GitResult };
  'git:branch': { args: [name: string]; result: GitResult };
  'git:resolve': { args: [path: string]; result: GitResult };
  'git:abort': { args: []; result: GitResult };
  'git:continue': { args: []; result: GitResult };
  'git:identity': { args: [name: string, email: string, everywhere: boolean]; result: GitResult };
  'git:globalIdentity': { args: []; result: GitIdentity };
  'git:diff': { args: [path: string, staged: boolean, from: string | null]; result: GitDiffFile };
  'git:commitDetail': { args: [sha: string]; result: GitCommitDetail };
  'targets:list': { args: []; result: TargetsResult };
  'targets:create': { args: []; result: string };
  'templates:list': { args: []; result: ProjectTemplate[] };
  'templates:create': { args: [id: string]; result: { root: string; open: string | null } | null };
  /** Asks where, then writes a generated project there; paths are relative to it. */
  'project:create': {
    args: [name: string, files: WrittenFile[], open: boolean];
    result: ProjectCreated | null;
  };
  /** A stored pass or detail as the engine returned it, or null. */
  'passCache:get': { args: [key: PassCacheKey]; result: string | null };
  'passCache:put': { args: [key: PassCacheKey, value: string]; result: void };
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
  'connections:changed': { payload: ConnectionsState };
  /** A sign-in moved on; `done` when it ended either way. */
  'connections:signIn': { payload: SignIn & { done?: boolean } };
  /** The repository changed: a command ran here or git ran elsewhere. */
  'git:changed': { payload: null };
  'models:customChanged': { payload: CustomModel[] };
  /** The list of downloads changed, or one moved on. */
  'hub:downloads': { payload: Download[] };
  /** Something for the window to do; it answers on `app:reply`. */
  'app:command': { payload: AppRequest };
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
  'fs:exists': true,
  'fs:write': true,
  'fs:writeFiles': true,
  'fs:create': true,
  'fs:rename': true,
  'fs:trash': true,
  'files:unsaved': true,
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
  'models:custom': true,
  'models:customDelete': true,
  'papers:read': true,
  'app:reply': true,
  'models:open': true,
  'models:recent': true,
  'models:scan': true,
  'models:library': true,
  'datasets:open': true,
  'datasets:recent': true,
  'datasets:scan': true,
  'datasets:library': true,
  'hub:search': true,
  'hub:model': true,
  'hub:dataset': true,
  'hub:paper': true,
  'hub:card': true,
  'hub:rows': true,
  'hub:picture': true,
  'hub:files': true,
  'hub:downloads': true,
  'hub:downloadModel': true,
  'hub:downloadDataset': true,
  'hub:retry': true,
  'hub:cancel': true,
  'hub:remove': true,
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
  'agent:new': true,
  'agent:handoff': true,
  'agent:choose': true,
  'agent:conversations': true,
  'agent:open': true,
  'agent:remove': true,
  'agent:choice': true,
  'connections:state': true,
  'connections:refresh': true,
  'connections:add': true,
  'connections:update': true,
  'connections:remove': true,
  'connections:default': true,
  'connections:signIn': true,
  'connections:signInCode': true,
  'connections:cancelSignIn': true,
  'connections:openSignIn': true,
  'connections:signOut': true,
  'connections:models': true,
  'connections:usage': true,
  'connections:cli': true,
  'git:overview': true,
  'git:init': true,
  'git:stage': true,
  'git:unstage': true,
  'git:discard': true,
  'git:commit': true,
  'git:uncommit': true,
  'git:reword': true,
  'git:squash': true,
  'git:fetch': true,
  'git:pull': true,
  'git:push': true,
  'git:switch': true,
  'git:branch': true,
  'git:resolve': true,
  'git:abort': true,
  'git:continue': true,
  'git:identity': true,
  'git:globalIdentity': true,
  'git:diff': true,
  'git:commitDetail': true,
  'targets:list': true,
  'targets:create': true,
  'templates:list': true,
  'templates:create': true,
  'project:create': true,
  'passCache:get': true,
  'passCache:put': true,
};

const EVENTS: Record<EventChannel, true> = {
  'settings:changed': true,
  'workspace:changed': true,
  'fs:changed': true,
  'models:customChanged': true,
  'app:command': true,
  'engine:status': true,
  'engine:notification': true,
  'output:append': true,
  'terminal:data': true,
  'terminal:exit': true,
  'agent:update': true,
  'connections:changed': true,
  'connections:signIn': true,
  'git:changed': true,
  'hub:downloads': true,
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
