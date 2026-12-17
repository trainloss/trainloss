/**
 * The contract between the main process and the renderer. Every request channel the
 * renderer may call is listed in `IpcRequests`, and every event the main process may
 * push is listed in `IpcEvents`. The preload script only forwards channels named here.
 */

export type Platform = 'darwin' | 'win32' | 'linux';

export interface AppInfo {
  version: string;
  platform: Platform;
  versions: { electron: string; chrome: string; node: string };
}

export interface IpcRequests {
  'app:info': { args: []; result: AppInfo };
}

export interface IpcEvents {
  'app:ping': { payload: number };
}

export type RequestChannel = keyof IpcRequests;
export type EventChannel = keyof IpcEvents;

export const REQUEST_CHANNELS = ['app:info'] as const satisfies readonly RequestChannel[];

export const EVENT_CHANNELS = ['app:ping'] as const satisfies readonly EventChannel[];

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
