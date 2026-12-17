/// <reference types="vite/client" />

import type { TrainLossBridge } from '@shared/ipc';

declare global {
  interface Window {
    trainloss: TrainLossBridge;
  }
}
