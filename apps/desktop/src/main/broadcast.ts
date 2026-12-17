import { BrowserWindow } from 'electron';
import type { EventChannel, IpcEvents } from '@shared/ipc';

export function broadcast<C extends EventChannel>(
  channel: C,
  payload: IpcEvents[C]['payload'],
): void {
  for (const window of BrowserWindow.getAllWindows()) {
    if (!window.isDestroyed()) window.webContents.send(channel, payload);
  }
}
