import { create } from 'zustand';
import { MISSING_DEPENDENCY, type EngineStatus } from '@shared/engine';
import { invoke, subscribe } from '../lib/bridge';

export const useEngine = create<EngineStatus>()(() => ({
  state: 'stopped',
  interpreter: null,
  pythonVersion: null,
  error: null,
}));

export class EngineError extends Error {
  constructor(
    message: string,
    readonly code: number,
  ) {
    super(message);
  }

  get missingDependency(): boolean {
    return this.code === MISSING_DEPENDENCY;
  }
}

/** Calls an engine method, starting the engine first if it is not running. */
export async function callEngine<T>(
  method: string,
  params: Record<string, unknown> = {},
): Promise<T> {
  const result = await invoke('engine:call', method, params);
  if (!result.ok) throw new EngineError(result.message, result.code);
  return result.value as T;
}

export async function initEngine(): Promise<void> {
  subscribe('engine:status', (status) => useEngine.setState(status));
  useEngine.setState(await invoke('engine:status'));
}
