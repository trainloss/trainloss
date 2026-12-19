import { join } from 'node:path';
import { app } from 'electron';
import {
  CONTEXT_CHOICES,
  type AgentChoice,
  type AgentContext,
  type AgentState,
  type ContextChoice,
  type ConversationSummary,
} from '@shared/agent';
import { broadcast } from '../broadcast';
import { getSetting } from '../settings';
import { currentWorkspace, onWorkspaceChange } from '../workspace';
import { stopSignIns } from './connections';
import { ConversationStore } from './conversations';
import { compactConversation, oneShot, runTurn } from './runner';
import { AgentService } from './service';

export { systemPrompt } from './runner';

function root(): string | null {
  return currentWorkspace()?.root ?? null;
}

let service: AgentService | null = null;

function agent(): AgentService {
  service ??= new AgentService({
    update: (update) => broadcast('agent:update', update),
    store: new ConversationStore(join(app.getPath('userData'), 'conversations')),
    project: () => root() ?? '',
    mode: async () => ({
      mode: await getSetting('agent.conversations'),
      askPercent: await getSetting('agent.askThreshold'),
    }),
    backend: {
      turn: (record, items, text, context, sink, signal) =>
        runTurn(record, items, text, context, root(), sink, signal),
      compact: (record, items, signal) => compactConversation(record, items, root(), signal),
      oneShot: (record, prompt, signal) => oneShot(record, prompt, root(), signal),
    },
  });
  return service;
}

let loaded: Promise<void> | null = null;

/** Loads the open project's conversation and follows the folder as it changes. */
export function initAgent(): void {
  loaded = agent().load();
  onWorkspaceChange(() => {
    loaded = agent().load();
  });
  app.on('before-quit', () => {
    agent().stop();
    stopSignIns();
  });
}

export async function agentState(): Promise<AgentState> {
  await loaded;
  return agent().state();
}

export function sendToAgent(text: unknown, context: unknown): void {
  if (typeof text !== 'string') return;
  const active =
    context && typeof context === 'object' ? (context as AgentContext).activeFile : null;
  // Runs in the background; progress and errors arrive as updates.
  void agent()
    .send(text, { activeFile: typeof active === 'string' ? active : null })
    .catch(() => undefined);
}

export function chooseForContext(choice: unknown): void {
  if (!CONTEXT_CHOICES.some((entry) => entry.id === choice)) return;
  void agent()
    .choose(choice as ContextChoice)
    .catch(() => undefined);
}

export function approveAgentCall(id: unknown, allow: unknown): void {
  if (typeof id === 'string') agent().approve(id, allow === true);
}

export function stopAgent(): void {
  agent().stop();
}

export async function newConversation(): Promise<void> {
  await agent().newConversation();
}

export async function handOffConversation(): Promise<void> {
  await agent().handoffNow();
}

export async function listConversations(): Promise<ConversationSummary[]> {
  await loaded;
  return agent().list();
}

export async function openConversation(id: unknown): Promise<void> {
  if (typeof id === 'string') await agent().open(id);
}

export async function removeConversation(id: unknown): Promise<void> {
  if (typeof id === 'string') await agent().remove(id);
}

export async function setAgentChoice(choice: unknown): Promise<void> {
  if (!choice || typeof choice !== 'object') return;
  const { connectionId, model } = choice as Partial<AgentChoice>;
  await agent().setChoice({
    connectionId: typeof connectionId === 'string' && connectionId ? connectionId : null,
    model: typeof model === 'string' ? model.slice(0, 200) : '',
  });
}
