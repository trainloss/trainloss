import { join, resolve } from 'node:path';
import { app, BrowserWindow, Menu } from 'electron';
import { initAgent, stopAgent } from './agent';
import { engine } from './engine/engine';
import { stopAppToolServer } from './agent/app-server';
import { initGit } from './git';
import { downloads } from './hub/service';
import { registerIpc } from './ipc';
import { loadLoginPath } from './login-path';
import { menuTemplate } from './menu';
import { handleAppScheme, registerAppScheme } from './protocol';
import { applySecurityDefaults } from './security';
import { initSettings } from './settings';
import { allTerminalsExited, hasTerminals, killAllTerminals } from './terminal';
import { answerForClosing, closingNeedsAnswer } from './unsaved';
import { createMainWindow } from './window';
import { restoreLastWorkspace } from './workspace';

app.setName('TrainLoss');
// Started now so the engine has the shell's PATH by the time it looks for Python.
void loadLoginPath();

// `--user-data-dir=<path>` keeps settings and state in a separate folder, which tests
// and screenshots use to start from a known state.
const userDataArg = process.argv.find((arg) => arg.startsWith('--user-data-dir='));
if (userDataArg) app.setPath('userData', resolve(userDataArg.slice('--user-data-dir='.length)));

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  registerAppScheme();

  app.on('second-instance', () => {
    const [window] = BrowserWindow.getAllWindows();
    if (!window) return;
    if (window.isMinimized()) window.restore();
    window.focus();
  });

  void app.whenReady().then(async () => {
    if (process.platform === 'win32') app.setAppUserModelId('com.trainloss.desktop');
    const dev = Boolean(process.env['ELECTRON_RENDERER_URL']);
    Menu.setApplicationMenu(
      Menu.buildFromTemplate(menuTemplate(process.platform === 'darwin', dev)),
    );
    applySecurityDefaults();
    handleAppScheme(join(__dirname, '../renderer'));
    registerIpc();
    await initSettings();
    initGit();
    initAgent();
    await restoreLastWorkspace();
    void downloads().restore();
    createMainWindow();

    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) createMainWindow();
    });
  });

  // Terminal processes get a moment to exit, so none outlive the app.
  let terminalsStopped = false;
  app.on('before-quit', (event) => {
    // Asked first: a quit the user cancels must leave the agent and terminals running.
    if (closingNeedsAnswer()) {
      event.preventDefault();
      void answerForClosing().then((yes) => {
        if (yes) app.quit();
      });
      return;
    }
    // Ends a command the agent is running.
    stopAgent();
    if (terminalsStopped || !hasTerminals()) return;
    event.preventDefault();
    terminalsStopped = true;
    killAllTerminals();
    void allTerminalsExited(2000).then(() => app.quit());
  });

  app.on('will-quit', () => {
    engine.stop();
    void stopAppToolServer();
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') app.quit();
  });
}
