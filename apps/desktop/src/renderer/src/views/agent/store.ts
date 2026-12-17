import { create } from 'zustand';
import type { AgentState } from '@shared/agent';
import { invoke, subscribe } from '../../lib/bridge';
import { notifyError } from '../../state/notifications';
import { applyUpdate } from './items';

export const useAgent = create<AgentState>()(() => ({ items: [], running: false }));

let syncing = false;

/** Follows the conversation, which the main process owns. */
export function syncAgent(): void {
  if (syncing) return;
  syncing = true;
  subscribe('agent:update', (update) => useAgent.setState((state) => applyUpdate(state, update)));
  invoke('agent:state')
    .then((state) => useAgent.setState(state))
    .catch(notifyError);
}

export function approveCall(id: string, allow: boolean): void {
  invoke('agent:approve', id, allow).catch(notifyError);
}
