import type { EventChannel, IpcEvents, IpcRequests, RequestChannel } from '@shared/ipc';

export function invoke<C extends RequestChannel>(
  channel: C,
  ...args: IpcRequests[C]['args']
): Promise<IpcRequests[C]['result']> {
  return window.trainloss.invoke(channel, ...args);
}

export function subscribe<C extends EventChannel>(
  channel: C,
  listener: (payload: IpcEvents[C]['payload']) => void,
): () => void {
  return window.trainloss.on(channel, listener);
}

/** Electron prefixes errors thrown in the main process; this strips that prefix. */
export function errorMessage(error: unknown): string {
  const message = error instanceof Error ? error.message : String(error);
  return message.replace(/^Error invoking remote method '[^']+': (Error: )?/, '');
}
