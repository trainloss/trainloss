import { randomUUID } from 'node:crypto';
import { BrowserWindow } from 'electron';
import type { AppCommand, AppReply } from '@shared/app-commands';

/**
 * Requests from the main process to the window, for the agent's app tools and for saving
 * files before the window closes. The window owns the open tabs, the model edits and the
 * PDF reader, so it carries out the command and answers with text.
 */

const TIMEOUT_MS = 60_000;

const waiting = new Map<
  string,
  { resolve(text: string): void; reject(error: Error): void; timer: NodeJS.Timeout }
>();

export function askApp(command: AppCommand, timeoutMs = TIMEOUT_MS): Promise<string> {
  const window = BrowserWindow.getAllWindows().find((candidate) => !candidate.isDestroyed());
  if (!window) return Promise.reject(new Error('TrainLoss has no window open'));
  const id = randomUUID();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      waiting.delete(id);
      reject(new Error('The TrainLoss window did not answer'));
    }, timeoutMs);
    waiting.set(id, { resolve, reject, timer });
    window.webContents.send('app:command', { id, command });
  });
}

/** The window's answer to a command. */
export function receiveAppReply(reply: AppReply): void {
  const entry = waiting.get(reply.id);
  if (!entry) return;
  waiting.delete(reply.id);
  clearTimeout(entry.timer);
  if (reply.ok) entry.resolve(reply.text);
  else entry.reject(new Error(reply.text));
}
