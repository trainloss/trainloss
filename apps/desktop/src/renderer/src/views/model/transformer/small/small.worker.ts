/// <reference lib="webworker" />
import type { SmallRequest, SmallResponse } from './protocol';
import { trainSmallest } from './train';

/** Trains the small model off the main thread, so a long text does not freeze the window. */

const scope = self as unknown as DedicatedWorkerGlobalScope;

scope.onmessage = (event: MessageEvent<SmallRequest>) => {
  const request = event.data;
  try {
    const trained = trainSmallest(request.spec, request.vocab, request.tokens, request.lesson);
    const message: SmallResponse = { key: request.key, trained };
    scope.postMessage(
      message,
      trained.snapshots.map((snapshot) => snapshot.values.buffer),
    );
  } catch (error) {
    const message: SmallResponse = {
      key: request.key,
      error: error instanceof Error ? error.message : String(error),
    };
    scope.postMessage(message);
  }
};
