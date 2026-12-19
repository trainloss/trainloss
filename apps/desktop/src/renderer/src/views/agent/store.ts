import { create } from 'zustand';
import type {
  AgentChoice,
  AgentReference,
  AgentState,
  ContextChoice,
  ConversationSummary,
} from '@shared/agent';
import { paperKey, type PdfSource } from '@shared/papers';
import { invoke, subscribe } from '../../lib/bridge';
import { useLayout } from '../../state/layout';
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

/** Papers the user attached to the next message. */
export const useAgentDraft = create<{ references: AgentReference[] }>()(() => ({
  references: [],
}));

export function referenceKey(reference: AgentReference): string {
  return reference.kind === 'paper' ? paperKey(reference.ref) : reference.path;
}

/** Attaches a paper or a PDF to the next message and shows the agent. */
export function referencePdf(source: PdfSource, title: string): void {
  const reference: AgentReference =
    source.kind === 'paper'
      ? { kind: 'paper', ref: source.ref, title }
      : { kind: 'pdf', path: source.path, title };
  const key = referenceKey(reference);
  useAgentDraft.setState((state) =>
    state.references.some((known) => referenceKey(known) === key)
      ? state
      : { references: [...state.references, reference] },
  );
  showConversations(false);
  useLayout.getState().showAgent(true);
}

export function dropReference(key: string): void {
  useAgentDraft.setState((state) => ({
    references: state.references.filter((reference) => referenceKey(reference) !== key),
  }));
}

export function sendMessage(text: string, activeFile: string | null): void {
  const { references } = useAgentDraft.getState();
  useAgentDraft.setState({ references: [] });
  invoke('agent:send', text, { activeFile, references }).catch(notifyError);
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
