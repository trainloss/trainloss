import { join } from 'node:path';
import { BrowserWindow, nativeTheme } from 'electron';
import icon from '../../resources/icon.png?asset';
import { engine } from './engine/engine';
import { APP_ORIGIN } from './protocol';
import { killAllTerminals } from './terminal';
import { answerForClosing, closingNeedsAnswer, setUnsaved } from './unsaved';

export const TITLE_BAR_HEIGHT = 36;

export function createMainWindow(): BrowserWindow {
  const isMac = process.platform === 'darwin';

  const window = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 960,
    minHeight: 600,
    show: false,
    backgroundColor: nativeTheme.shouldUseDarkColors ? '#15181e' : '#f6f5f2',
    titleBarStyle: 'hidden',
    ...(isMac
      ? { trafficLightPosition: { x: 14, y: 11 } }
      : {
          // The window and taskbar icon; macOS takes the app bundle's.
          icon,
          titleBarOverlay: {
            color: nativeTheme.shouldUseDarkColors ? '#1e2228' : '#e6e5e0',
            symbolColor: nativeTheme.shouldUseDarkColors ? '#b3b8c2' : '#565c69',
            height: TITLE_BAR_HEIGHT,
          },
        }),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
      webviewTag: false,
      spellcheck: false,
    },
  });

  window.once('ready-to-show', () => window.show());

  window.on('close', (event) => {
    if (!closingNeedsAnswer()) return;
    event.preventDefault();
    void answerForClosing().then((yes) => {
      if (yes && !window.isDestroyed()) window.close();
    });
  });

  // Kernels and terminals belong to the page that started them. A reloaded page cannot
  // reach them.
  let loaded = false;
  window.webContents.on('did-navigate', () => {
    setUnsaved([]);
    if (loaded) {
      void engine.shutdownKernels();
      killAllTerminals();
    }
    loaded = true;
  });
  window.on('closed', () => {
    setUnsaved([]);
    void engine.shutdownKernels();
    killAllTerminals();
  });

  const devServer = process.env['ELECTRON_RENDERER_URL'];
  if (devServer) void window.loadURL(devServer);
  else void window.loadURL(`${APP_ORIGIN}/index.html`);

  return window;
}
