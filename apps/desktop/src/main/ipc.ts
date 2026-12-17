import { app, ipcMain, type IpcMainInvokeEvent } from 'electron';
import type { IpcRequests, Platform, RequestChannel } from '@shared/ipc';
import { APP_ORIGIN } from './protocol';

type Handler<C extends RequestChannel> = (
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
    return handler(...(args as IpcRequests[C]['args']));
  });
}

export function registerIpc(): void {
  handle('app:info', () => ({
    version: app.getVersion(),
    platform: process.platform as Platform,
    versions: {
      electron: process.versions.electron,
      chrome: process.versions.chrome,
      node: process.versions.node,
    },
  }));
}
