import { totalmem } from 'node:os';
import { app, BrowserWindow, clipboard, dialog, ipcMain, type IpcMainInvokeEvent } from 'electron';
import type { IpcRequests, Platform, RequestChannel } from '@shared/ipc';
import { isAllowedEngineMethod } from '@shared/engine';
import type { HubResult } from '@shared/hub';
import { SECRET_KEYS } from '@shared/settings';
import {
  agentState,
  approveAgentCall,
  chooseForContext,
  handOffConversation,
  listConversations,
  newConversation,
  openConversation,
  removeConversation,
  sendToAgent,
  setAgentChoice,
  stopAgent,
} from './agent';
import {
  addConnection,
  cancelSignIn,
  cliInfo,
  connectionModels,
  connectionsState,
  connectionUsage,
  openSignInPage,
  refreshConnections,
  removeConnection,
  setDefaultConnection,
  signIn,
  signInCode,
  signOut,
  updateConnection,
} from './agent/connections';
import { showContextMenu } from './context-menu';
import { engine } from './engine/engine';
import * as git from './git';
import { chooseDataset, datasetLibrary, recentDatasets, scanDatasets } from './datasets';
import { checkEngineParams } from './engine/params';
import { installPackages } from './engine/install';
import { inWords } from './file-errors';
import {
  hubClient,
  readCard,
  readDatasetDetails,
  readModelDetails,
  readPaperDetails,
  readPicture,
  readRows,
  searchHub,
} from './hub';
import { hubFailure } from './hub/client';
import {
  downloadDataset,
  downloadModel,
  downloads,
  removeDownload,
  subsetFiles,
} from './hub/service';
import { chooseModelFolder, inspectModel, recentModels, scanModels } from './models';
import { modelLibrary } from './models/library';
import { receiveAppReply } from './app-bridge';
import { customModels, deleteCustomModel } from './custom-models';
import { papers } from './papers';
import { isPaperRef } from '@shared/papers';
import { outputHistory } from './output';
import { APP_ORIGIN } from './protocol';
import { secretStatus, setSecret } from './secrets';
import { createTargets, readTargets } from './targets';
import { getCachedPass, putCachedPass } from './pass-cache';
import { createProject } from './projects';
import { reveal } from './reveal';
import { createFromTemplate, listTemplates } from './templates';
import { readRun, scanRuns } from './runs';
import { createTerminal, killTerminal, resizeTerminal, writeTerminal } from './terminal';
import { setUnsaved } from './unsaved';
import { allSettings, setSetting } from './settings';
import {
  closeWorkspace,
  createEntry,
  currentWorkspace,
  filesExist,
  listDirectory,
  openWorkspace,
  readBinaryFile,
  readTextFile,
  recentWorkspaces,
  renameEntry,
  trashEntry,
  writeFiles,
  writeTextFile,
} from './workspace';

interface HandlerContext {
  window: BrowserWindow | null;
}

type Handler<C extends RequestChannel> = (
  context: HandlerContext,
  ...args: IpcRequests[C]['args']
) => IpcRequests[C]['result'] | Promise<IpcRequests[C]['result']>;

function isTrustedSender(event: IpcMainInvokeEvent): boolean {
  const url = event.senderFrame?.url ?? '';
  const devServer = process.env['ELECTRON_RENDERER_URL'];
  if (devServer && url.startsWith(devServer)) return true;
  return url.startsWith(`${APP_ORIGIN}/`);
}

export function handle<C extends RequestChannel>(channel: C, handler: Handler<C>): void {
  ipcMain.handle(channel, (event, ...args) => {
    if (!isTrustedSender(event)) throw new Error('Untrusted sender');
    const context = { window: BrowserWindow.fromWebContents(event.sender) };
    return handler(context, ...(args as IpcRequests[C]['args']));
  });
}

/** A failure on the Hub is an answer too: the page shows what can be done about it. */
async function answer<T>(ask: () => Promise<T>): Promise<HubResult<T>> {
  try {
    return { ok: true, value: await ask() };
  } catch (error) {
    return { ok: false, failure: hubFailure(error) };
  }
}

export function registerIpc(): void {
  handle('app:info', () => ({
    version: app.getVersion(),
    platform: process.platform as Platform,
    memory: totalmem(),
    versions: {
      electron: process.versions.electron,
      chrome: process.versions.chrome,
      node: process.versions.node,
    },
  }));

  handle('workspace:current', () => currentWorkspace());
  handle('workspace:recent', () => recentWorkspaces());
  handle('workspace:open', (_context, path) => openWorkspace(path));
  handle('workspace:close', () => closeWorkspace());

  handle('fs:list', (_context, dir) => inWords(dir, () => listDirectory(dir)));
  handle('fs:read', (_context, path) => inWords(path, () => readTextFile(path)));
  handle('fs:readBytes', (_context, path) => inWords(path, () => readBinaryFile(path)));
  handle('fs:exists', (_context, paths) => filesExist(paths));
  handle('fs:write', (_context, path, text, encoding) =>
    inWords(path, () => writeTextFile(path, text, encoding)),
  );
  handle('fs:writeFiles', (_context, files) => writeFiles(files));
  handle('fs:create', (_context, path, kind) => inWords(path, () => createEntry(path, kind)));
  handle('fs:rename', (_context, from, to) => inWords(from, () => renameEntry(from, to)));
  handle('fs:trash', (_context, path) => inWords(path, () => trashEntry(path)));
  handle('files:unsaved', (_context, names) => setUnsaved(names));

  handle('shell:reveal', (_context, path) => reveal(path));
  handle('clipboard:write', (_context, text) => clipboard.writeText(text));

  handle('menu:context', ({ window }, items) => (window ? showContextMenu(window, items) : null));
  handle('dialog:message', async ({ window }, spec) => {
    const options: Electron.MessageBoxOptions = { type: 'none', noLink: true, ...spec };
    const result = window
      ? await dialog.showMessageBox(window, options)
      : await dialog.showMessageBox(options);
    return result.response;
  });
  handle('dialog:openFile', async ({ window }, title) => {
    const options: Electron.OpenDialogOptions = { title, properties: ['openFile'] };
    const result = window
      ? await dialog.showOpenDialog(window, options)
      : await dialog.showOpenDialog(options);
    return result.canceled ? null : (result.filePaths[0] ?? null);
  });

  handle('settings:all', () => allSettings());
  handle('settings:set', (_context, key, value) => setSetting(key, value));
  handle('secrets:status', () => secretStatus());
  // Connection keys go through connections:update; only named secrets are set here.
  handle('secrets:set', async (_context, key, value) => {
    if (!(SECRET_KEYS as readonly string[]).includes(key))
      throw new Error(`Unknown secret: ${key}`);
    await setSecret(key, value);
    if (key !== 'huggingface.token') return;
    // Another account sees other repositories.
    hubClient().forget();
    await engine.updateToken();
  });

  handle('engine:status', () => engine.status);
  handle('engine:call', async (_context, method, params) => {
    if (!isAllowedEngineMethod(method)) {
      return { ok: false, code: -32601, message: `Method not allowed: ${method}` };
    }
    let checked: Record<string, unknown>;
    try {
      checked = await checkEngineParams(params ?? {});
    } catch (error) {
      return { ok: false, code: -32602, message: (error as Error).message };
    }
    return engine.call(method, checked);
  });
  handle('engine:restart', () => engine.restart());
  handle('engine:stop', () => engine.stop());
  handle('engine:install', (_context, packages) => installPackages(packages));
  handle('output:history', () => outputHistory());

  handle('models:inspect', (_context, source) => inspectModel(source));
  handle('models:custom', () => customModels().list());
  handle('models:customDelete', (_context, id) => deleteCustomModel(String(id)));
  handle('papers:read', (_context, ref) => {
    if (!isPaperRef(ref)) throw new Error('Not a paper');
    return papers().read(ref);
  });
  handle('app:reply', (_context, reply) => {
    if (reply && typeof reply.id === 'string' && typeof reply.text === 'string') {
      receiveAppReply({ id: reply.id, ok: reply.ok === true, text: reply.text });
    }
  });
  handle('models:open', () => chooseModelFolder());
  handle('models:recent', () => recentModels());
  handle('models:scan', () => scanModels());
  handle('models:library', () => modelLibrary());

  handle('datasets:open', (_context, kind) => chooseDataset(kind === 'folder' ? 'folder' : 'file'));
  handle('datasets:recent', () => recentDatasets());
  handle('datasets:scan', () => scanDatasets());
  handle('datasets:library', () => datasetLibrary());

  handle('hub:search', (_context, query, cursor) => answer(() => searchHub(query, cursor)));
  handle('hub:model', (_context, id) => answer(() => readModelDetails(id)));
  handle('hub:dataset', (_context, id) => answer(() => readDatasetDetails(id)));
  handle('hub:paper', (_context, id) => answer(() => readPaperDetails(id)));
  handle('hub:card', (_context, kind, id, revision) => answer(() => readCard(kind, id, revision)));
  handle('hub:rows', (_context, request) => answer(() => readRows(request)));
  handle('hub:picture', (_context, address) => answer(() => readPicture(address)));
  handle('hub:files', (_context, dataset, subset) => answer(() => subsetFiles(dataset, subset)));
  handle('hub:downloads', () => downloads().list());
  handle('hub:downloadModel', (_context, id) => downloadModel(id));
  handle('hub:downloadDataset', (_context, request) => downloadDataset(request));
  handle('hub:retry', (_context, id) => downloads().retry(id));
  handle('hub:cancel', (_context, id) => downloads().cancel(id));
  handle('hub:remove', (_context, kind, id) => removeDownload(kind, id));

  handle('runs:scan', () => scanRuns());
  handle('runs:read', (_context, path, offset) => readRun(path, offset));
  handle('engine:interpreter', () => engine.resolveInterpreter());
  handle('agent:state', () => agentState());
  handle('agent:send', (_context, text, context) => sendToAgent(text, context));
  handle('agent:approve', (_context, id, allow) => approveAgentCall(id, allow));
  handle('agent:stop', () => stopAgent());
  handle('agent:new', () => newConversation());
  handle('agent:handoff', () => handOffConversation());
  handle('agent:choose', (_context, choice) => chooseForContext(choice));
  handle('agent:conversations', () => listConversations());
  handle('agent:open', (_context, id) => openConversation(id));
  handle('agent:remove', (_context, id) => removeConversation(id));
  handle('agent:choice', (_context, choice) => setAgentChoice(choice));
  handle('connections:state', () => connectionsState());
  handle('connections:refresh', () => refreshConnections());
  handle('connections:add', (_context, input) => addConnection(input));
  handle('connections:update', (_context, id, changes) => updateConnection(id, changes));
  handle('connections:remove', (_context, id) => removeConnection(id));
  handle('connections:default', (_context, id) => setDefaultConnection(id));
  handle('connections:signIn', (_context, id) => signIn(id));
  handle('connections:signInCode', (_context, id, code) => signInCode(id, code));
  handle('connections:cancelSignIn', (_context, id) => cancelSignIn(id));
  handle('connections:openSignIn', (_context, id) => openSignInPage(id));
  handle('connections:signOut', (_context, id) => signOut(id));
  handle('connections:models', (_context, id, fresh) => connectionModels(id, fresh === true));
  handle('connections:usage', (_context, id) => connectionUsage(id));
  handle('connections:cli', () => cliInfo());
  handle('git:overview', () => git.gitOverview());
  handle('git:init', () => git.gitInit());
  handle('git:stage', (_context, paths) => git.gitStage(paths));
  handle('git:unstage', (_context, paths) => git.gitUnstage(paths));
  handle('git:discard', (_context, paths) => git.gitDiscard(paths));
  handle('git:commit', (_context, message, amend) => git.gitCommit(message, amend));
  handle('git:uncommit', () => git.gitUncommit());
  handle('git:reword', (_context, sha, message) => git.gitReword(sha, message));
  handle('git:squash', (_context, count, message) => git.gitSquash(count, message));
  handle('git:fetch', () => git.gitFetch());
  handle('git:pull', (_context, choice, message) => git.gitPull(choice, message));
  handle('git:push', () => git.gitPush());
  handle('git:switch', (_context, branch, remote) => git.gitSwitch(branch, remote));
  handle('git:branch', (_context, name) => git.gitBranch(name));
  handle('git:resolve', (_context, path) => git.gitResolve(path));
  handle('git:abort', () => git.gitAbort());
  handle('git:continue', () => git.gitContinue());
  handle('git:identity', (_context, name, email, everywhere) =>
    git.gitIdentity(name, email, everywhere),
  );
  handle('git:globalIdentity', () => git.gitGlobalIdentity());
  handle('git:diff', (_context, path, staged, from) => git.gitDiff(path, staged, from));
  handle('git:commitDetail', (_context, sha) => git.gitCommitDetail(sha));
  handle('targets:list', () => readTargets());
  handle('targets:create', () => createTargets());
  handle('templates:list', () => listTemplates());
  handle('templates:create', (_context, id) => createFromTemplate(id));
  handle('project:create', (_context, name, files, open) => createProject(name, files, open));
  handle('passCache:get', (_context, key) => getCachedPass(key));
  handle('passCache:put', (_context, key, value) => putCachedPass(key, value));
  handle('terminal:create', (_context, cols, rows) => createTerminal(cols, rows));
  handle('terminal:write', (_context, id, data) => writeTerminal(id, data));
  handle('terminal:resize', (_context, id, cols, rows) => resizeTerminal(id, cols, rows));
  handle('terminal:kill', (_context, id) => killTerminal(id));
}
