import { agentKeyName, AGENT_PROVIDERS, type AgentProviderId } from '@shared/settings';
import { DEFAULT_ANTHROPIC_MODEL, type AgentContext, type AgentState } from '@shared/agent';
import { broadcast } from '../broadcast';
import { readSecret } from '../secrets';
import { getSetting } from '../settings';
import { currentWorkspace } from '../workspace';
import { AgentSession } from './session';
import { TOOLS } from './tools';
import { SetupError, type Provider } from './types';

const PLATFORM_NAMES: Partial<Record<NodeJS.Platform, string>> = {
  win32: 'Windows',
  darwin: 'macOS',
  linux: 'Linux',
};

function providerName(id: AgentProviderId): string {
  return AGENT_PROVIDERS.find((provider) => provider.value === id)?.label ?? id;
}

/**
 * Kept the same for a whole conversation in one folder, so providers can cache it.
 */
export function systemPrompt(root: string | null, platform: NodeJS.Platform): string {
  return [
    'You are the agent in TrainLoss, a desktop workbench for machine learning workloads: training code, notebooks, training runs and views of the models they produce.',
    root
      ? `The user's project folder is ${root}. Paths you pass to tools are relative to it, and tools cannot reach files outside it.`
      : 'No project folder is open, so file and command tools will fail. Ask the user to open a folder if the task needs one.',
    `The computer runs ${PLATFORM_NAMES[platform] ?? platform}.`,
    'Read files before changing them, and change only what the task needs. Use edit_file for changes to existing files.',
    'run_command is for short commands such as installing a package, running tests or checking a version. Do not start training runs with it; give the user the command to run in the terminal instead.',
    'The user approves every file change and command before it runs. If they deny one, ask what they want instead of trying the same call again.',
    'When the user asks about a model, a dataset or a training run in the project, inspect it with the tools rather than guessing.',
    'Write in plain, short sentences. Use Markdown for code and lists.',
  ].join('\n\n');
}

async function createProvider(): Promise<{ provider: Provider; model: string }> {
  const id = await getSetting('agent.provider');
  const name = providerName(id);
  const model = (await getSetting('agent.model')).trim();
  const baseUrl = (await getSetting('agent.baseUrl')).trim();
  const apiKey = await readSecret(agentKeyName(id));

  if (id === 'anthropic') {
    if (!apiKey) throw new SetupError(`No API key for ${name}`);
    const { anthropicProvider } = await import('./anthropic');
    const effort = await getSetting('agent.effort');
    return {
      provider: anthropicProvider({ apiKey, model, baseUrl, effort }),
      model: model || DEFAULT_ANTHROPIC_MODEL,
    };
  }

  if (!model) throw new SetupError(`No model set for ${name}`);
  if (id === 'openai-compatible' && !baseUrl) {
    throw new SetupError('No base URL set for the endpoint');
  }
  // Servers on this computer often need no key; the client still sends a header.
  if (!apiKey && id !== 'openai-compatible') throw new SetupError(`No API key for ${name}`);
  const { openAIProvider, GOOGLE_OPENAI_BASE_URL } = await import('./openai');
  const endpoint = baseUrl || (id === 'google' ? GOOGLE_OPENAI_BASE_URL : '');
  return {
    provider: openAIProvider({ apiKey: apiKey ?? 'none', model, baseUrl: endpoint }),
    model,
  };
}

let describeAnthropic: ((error: unknown) => string | null) | null = null;
let describeOpenAI: ((error: unknown, provider: string) => string | null) | null = null;

const session = new AgentSession({
  update: (update) => broadcast('agent:update', update),
  tools: TOOLS,
  provider: async () => {
    const created = await createProvider();
    // Error descriptions come from the SDK modules, which are loaded by now.
    describeAnthropic ??= (await import('./anthropic')).anthropicError;
    describeOpenAI ??= (await import('./openai')).openAIError;
    return created;
  },
  system: () => systemPrompt(currentWorkspace()?.root ?? null, process.platform),
  describeError: (error) =>
    describeAnthropic?.(error) ?? describeOpenAI?.(error, 'The provider') ?? null,
});

export function agentState(): AgentState {
  return session.state();
}

export function sendToAgent(text: unknown, context: unknown): void {
  if (typeof text !== 'string') return;
  const active =
    context && typeof context === 'object' ? (context as AgentContext).activeFile : null;
  // Runs in the background; progress and errors arrive as updates.
  void session
    .send(text, { activeFile: typeof active === 'string' ? active : null })
    .catch(() => undefined);
}

export function approveAgentCall(id: unknown, allow: unknown): void {
  if (typeof id === 'string') session.approve(id, allow === true);
}

export function stopAgent(): void {
  session.stop();
}

export function resetAgent(): void {
  session.reset();
}
