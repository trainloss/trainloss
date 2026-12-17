import { app, session, shell, type WebContents } from 'electron';
import { APP_ORIGIN } from './protocol';

const EXTERNAL_PROTOCOLS = new Set(['https:', 'mailto:']);

function isAppUrl(url: string): boolean {
  const devServer = process.env['ELECTRON_RENDERER_URL'];
  if (devServer && url.startsWith(devServer)) return true;
  return url.startsWith(`${APP_ORIGIN}/`);
}

export function openExternal(url: string): void {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return;
  }
  if (EXTERNAL_PROTOCOLS.has(parsed.protocol)) void shell.openExternal(parsed.toString());
}

/** Keeps every window on the app origin and sends other links to the system browser. */
function guardContents(contents: WebContents): void {
  contents.setWindowOpenHandler(({ url }) => {
    openExternal(url);
    return { action: 'deny' };
  });
  contents.on('will-navigate', (event, url) => {
    if (!isAppUrl(url)) {
      event.preventDefault();
      openExternal(url);
    }
  });
  contents.on('will-attach-webview', (event) => event.preventDefault());
}

export function applySecurityDefaults(): void {
  session.defaultSession.setPermissionRequestHandler((_contents, _permission, callback) =>
    callback(false),
  );
  session.defaultSession.setPermissionCheckHandler(() => false);
  app.on('web-contents-created', (_event, contents) => guardContents(contents));
}
