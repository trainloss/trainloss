import type { Ablations, NetworkSpec, PassInput, PassStep } from '@trainloss/models';
import { useEffect, useRef, useState } from 'react';
import type { PassMessage, PassRequest } from './pass-protocol';

export interface PassRun {
  input: PassInput;
  spec: NetworkSpec;
  ablations: Ablations;
  trained: ReadonlyMap<string, Float32Array>;
  perceptron: boolean;
  /** Changes whenever anything above changes; the pass reruns when it does. */
  key: string;
}

export interface PassState {
  steps: PassStep[];
  total: number;
  running: boolean;
  error: string | null;
  elapsedMs: number | null;
  /** Weights trained in the worker, such as the perceptron's response layer. */
  trained: { tensors: Map<string, Float32Array>; note: string } | null;
}

/** What the worker has sent back for one run. */
interface Progress {
  key: string;
  steps: PassStep[];
  total: number;
  done: boolean;
  error: string | null;
  elapsedMs: number | null;
}

function startWorker(): Worker {
  return new Worker(new URL('./pass.worker.ts', import.meta.url), { type: 'module' });
}

/**
 * Runs a pass in a worker whenever the run changes. A pass still going when the input
 * changes is stopped by replacing the worker, since a pass cannot be interrupted.
 */
export function usePass(run: PassRun | null): PassState {
  const worker = useRef<Worker | null>(null);
  const busy = useRef(false);
  const requestId = useRef(0);
  const frame = useRef<number | null>(null);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [trained, setTrained] = useState<PassState['trained']>(null);

  useEffect(
    () => () => {
      worker.current?.terminate();
      worker.current = null;
      if (frame.current !== null) cancelAnimationFrame(frame.current);
    },
    [],
  );

  const key = run?.key ?? null;
  useEffect(() => {
    if (!run || key === null) return;
    if (busy.current) {
      worker.current?.terminate();
      worker.current = null;
    }
    const current = worker.current ?? startWorker();
    worker.current = current;
    requestId.current += 1;
    const id = requestId.current;
    busy.current = true;
    const steps: PassStep[] = [];
    let total = 0;

    const publish = (patch: Partial<Progress> = {}) =>
      setProgress({
        key,
        steps: steps.slice(),
        total,
        done: false,
        error: null,
        elapsedMs: null,
        ...patch,
      });

    // Step updates are batched to one render per frame.
    const schedule = () => {
      if (frame.current !== null) return;
      frame.current = requestAnimationFrame(() => {
        frame.current = null;
        publish();
      });
    };
    const finish = (patch: Partial<Progress>) => {
      busy.current = false;
      if (frame.current !== null) cancelAnimationFrame(frame.current);
      frame.current = null;
      publish(patch);
    };

    const onMessage = (event: MessageEvent<PassMessage>) => {
      const message = event.data;
      if (message.id !== id) return;
      switch (message.kind) {
        case 'trained':
          setTrained({ tensors: new Map(message.tensors), note: message.note });
          return;
        case 'step': {
          const previous = steps[message.index - 1];
          const input = message.readsPrevious && previous ? previous.output : null;
          steps[message.index] = { ...message.step, input };
          total = message.total;
          schedule();
          return;
        }
        case 'done':
          finish({ done: true, elapsedMs: message.elapsedMs });
          return;
        case 'error':
          finish({ done: true, error: message.message });
          return;
      }
    };
    const onError = (event: ErrorEvent) =>
      finish({ done: true, error: event.message || 'The pass stopped' });
    current.addEventListener('message', onMessage);
    current.addEventListener('error', onError);
    const request: PassRequest = {
      id,
      spec: run.spec,
      input: run.input,
      ablations: run.ablations,
      trained: [...run.trained],
      perceptron: run.perceptron,
    };
    current.postMessage(request);
    return () => {
      current.removeEventListener('message', onMessage);
      current.removeEventListener('error', onError);
    };
    // Only the key decides when to run again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  // Results from an earlier run are not shown while the current one starts.
  const shown = progress && progress.key === key ? progress : null;
  return {
    steps: shown?.steps ?? [],
    total: shown?.total ?? 0,
    running: key !== null && !shown?.done,
    error: shown?.error ?? null,
    elapsedMs: shown?.elapsedMs ?? null,
    trained,
  };
}
