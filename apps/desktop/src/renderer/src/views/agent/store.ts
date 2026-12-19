import { create } from 'zustand';
import type { AgentChoice, AgentState, ContextChoice, ConversationSummary } from '@shared/agent';
import { invoke, subscribe } from '../../lib/bridge';
import { notifyError } from '../../state/notifications';
import { applyUpdate, EMPTY_AGENT } from './items';

export const useAgent = create<AgentState>()(() => EMPTY_AGENT);

/** What the agent panel shows: the conversation, or the list of earlier ones. */
export const useAgentPage = create<{ page: 'chat' | 'history' }>()(() => ({ page: 'chat' }));

export function showConversations(show: boolean): void {
  useAgentPage.setState({ page: show ? 'history' : 'chat' });
}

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

export function sendMessage(text: string, activeFile: string | null): void {
  invoke('agent:send', text, { activeFile }).catch(notifyError);
}

export function stopAgent(): void {
  invoke('agent:stop').catch(notifyError);
}

/** Starts a new conversation with nothing carried over. */
export function newConversation(): void {
  showConversations(false);
  invoke('agent:new').catch(notifyError);
}

/** Starts a new conversation that carries the work over. */
export function handOff(): void {
  showConversations(false);
  invoke('agent:handoff').catch(notifyError);
}

export function chooseForContext(choice: ContextChoice): void {
  invoke('agent:choose', choice).catch(notifyError);
}

export function setChoice(choice: AgentChoice): void {
  // Shown at once; the main process confirms it.
  useAgent.setState({ choice });
  invoke('agent:choice', choice).catch(notifyError);
}

export function listConversations(): Promise<ConversationSummary[]> {
  return invoke('agent:conversations');
}

export function openConversation(id: string): void {
  showConversations(false);
  invoke('agent:open', id).catch(notifyError);
}

export function removeConversation(id: string): Promise<void> {
  return invoke('agent:remove', id);
}
