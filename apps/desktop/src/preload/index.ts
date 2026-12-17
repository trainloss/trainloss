import { contextBridge, ipcRenderer, type IpcRendererEvent } from 'electron';
import {
  EVENT_CHANNELS,
  REQUEST_CHANNELS,
  type TrainLossBridge,
  type EventChannel,
  type Platform,
  type RequestChannel,
} from '@shared/ipc';

const requestChannels = new Set<string>(REQUEST_CHANNELS);
const eventChannels = new Set<string>(EVENT_CHANNELS);

const bridge: TrainLossBridge = {
  platform: process.platform as Platform,

  invoke(channel: RequestChannel, ...args: unknown[]) {
    if (!requestChannels.has(channel)) {
      return Promise.reject(new Error(`Unknown channel: ${channel}`));
    }
    return ipcRenderer.invoke(channel, ...args);
  },

  on(channel: EventChannel, listener: (payload: unknown) => void) {
    if (!eventChannels.has(channel)) throw new Error(`Unknown channel: ${channel}`);
    const wrapped = (_event: IpcRendererEvent, payload: unknown) => listener(payload);
    ipcRenderer.on(channel, wrapped);
    return () => {
      ipcRenderer.removeListener(channel, wrapped);
    };
  },
} as TrainLossBridge;

contextBridge.exposeInMainWorld('trainloss', bridge);
