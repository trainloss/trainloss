import { randomUUID } from 'node:crypto';
import type { AgentContext, AgentItem, AgentState, AgentUpdate } from '@shared/agent';
import { invalidInput } from './input';
import { SetupError, type Provider, type Tool, type ToolResult, type Turn } from './types';

/** Model turns allowed for one message, so a loop of tool calls ends. */
const MAX_TURNS = 40;
/** Streamed text is sent to the window at most this often. */
const FLUSH_MS = 50;

export interface SessionHooks {
  update(update: AgentUpdate): void;
  tools: Tool[];
  /** Creates the provider from current settings; throws with a message to show. */
  provider(): Promise<{ provider: Provider; model: string }>;
  system(): string;
  /** A message for an error from a provider, or null to show the error's own message. */
  describeError(error: unknown): string | null;
}

/**
 * One conversation with the agent. The history is only ever appended to: providers get
 * earlier turns back exactly as they produced them.
 */
export class AgentSession {
  private history: Turn[] = [];
  private items: AgentItem[] = [];
  private running = false;
  private controller: AbortController | null = null;
  private readonly approvals = new Map<string, (allow: boolean) => void>();
  private pending = new Map<string, AgentItem>();
  private timer: NodeJS.Timeout | null = null;

  constructor(private readonly hooks: SessionHooks) {}

  state(): AgentState {
    return { items: this.items, running: this.running };
  }

  private put(item: AgentItem, now = true): void {
    const index = this.items.findIndex((existing) => existing.id === item.id);
    if (index === -1) this.items = [...this.items, item];
    else this.items = this.items.map((existing) => (existing.id === item.id ? item : existing));
    this.pending.set(item.id, item);
    if (now) this.flush();
    else this.timer ??= setTimeout(() => this.flush(), FLUSH_MS);
  }

  private flush(): void {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    if (!this.pending.size) return;
    const items = [...this.pending.values()];
    this.pending.clear();
    this.hooks.update({ items });
  }

  private setRunning(running: boolean): void {
    this.running = running;
    this.flush();
    this.hooks.update({ running });
  }

  private error(message: string): void {
    this.put({ kind: 'error', id: randomUUID(), message });
  }

  approve(id: string, allow: boolean): void {
    this.approvals.get(id)?.(allow);
  }

  stop(): void {
    this.controller?.abort();
    for (const resolve of this.approvals.values()) resolve(false);
  }

  reset(): void {
    this.stop();
    this.history = [];
    this.items = [];
    this.pending.clear();
    this.hooks.update({ reset: true, items: [], running: this.running });
  }

  /** Answers tool calls left without results, so the history stays valid to send. */
  private closeOpenCalls(): void {
    const last = this.history[this.history.length - 1];
    if (last?.role !== 'assistant' || !last.calls.length) return;
    this.history.push({
      role: 'tools',
      results: last.calls.map((call) => ({
        id: call.id,
        output: 'The user stopped the agent before this call ran.',
        isError: true,
      })),
    });
  }

  async send(text: string, context: AgentContext): Promise<void> {
    if (this.running) throw new Error('The agent is already working');
    const message = text.trim();
    if (!message) return;
    this.put({ kind: 'user', id: randomUUID(), text: message });
    const preface = context.activeFile ? `Open file: ${context.activeFile}\n\n` : '';
    this.history.push({ role: 'user', text: preface + message });

    this.controller = new AbortController();
    const { signal } = this.controller;
    this.setRunning(true);
    try {
      const { provider, model } = await this.hooks.provider();
      for (let turns = 0; turns < MAX_TURNS && !signal.aborted; turns += 1) {
        let item: Extract<AgentItem, { kind: 'assistant' }> = {
          kind: 'assistant',
          id: randomUUID(),
          text: '',
          thinking: '',
          model,
        };
        const result = await provider.turn({
          system: this.hooks.system(),
          history: this.history,
          tools: this.hooks.tools,
          signal,
          onText: (delta) => {
            item = { ...item, text: item.text + delta };
            this.put(item, false);
          },
          onThinking: (delta) => {
            item = { ...item, thinking: item.thinking + delta };
            this.put(item, false);
          },
          onRestart: () => {
            item = { ...item, text: '', thinking: '' };
            this.put(item);
          },
        });
        item = { ...item, model: result.model, text: item.text || result.turn.text };
        if (item.text || item.thinking) this.put(item);
        this.history.push(result.turn);

        if (result.stop === 'refusal') {
          this.closeOpenCalls();
          this.error(
            result.detail
              ? `The model declined this request (${result.detail})`
              : 'The model declined this request',
          );
          return;
        }
        if (result.stop === 'length') {
          this.closeOpenCalls();
          this.error('The reply reached the output limit');
          return;
        }
        if (result.stop !== 'tools') return;

        const results: ToolResult[] = [];
        for (const call of result.turn.calls) {
          results.push(await this.runCall(call, signal));
        }
        this.history.push({ role: 'tools', results });
      }
      if (!signal.aborted) this.error(`Stopped after ${MAX_TURNS} model turns`);
    } catch (error) {
      this.closeOpenCalls();
      if (error instanceof SetupError) {
        this.put({ kind: 'error', id: randomUUID(), message: error.message, action: 'settings' });
      } else if (!signal.aborted) {
        this.error(this.hooks.describeError(error) ?? (error as Error).message ?? String(error));
      }
    } finally {
      this.controller = null;
      this.approvals.clear();
      this.setRunning(false);
    }
  }

  private async runCall(
    call: Extract<Turn, { role: 'assistant' }>['calls'][number],
    signal: AbortSignal,
  ): Promise<ToolResult> {
    const tool = this.hooks.tools.find((candidate) => candidate.name === call.name);
    const subject = tool ? call.input[tool.subject] : undefined;
    let item: Extract<AgentItem, { kind: 'tool' }> = {
      kind: 'tool',
      // Some servers reuse call ids across turns; the item needs its own.
      id: randomUUID(),
      name: call.name,
      subject: typeof subject === 'string' ? subject : '',
      input: call.input,
      status: 'running',
      output: '',
    };
    const finish = (status: 'done' | 'error' | 'denied', output: string): ToolResult => {
      item = { ...item, status, output };
      this.put(item);
      return { id: call.id, output, isError: status !== 'done' };
    };

    if (call.invalid !== undefined) {
      return finish('error', JSON.stringify({ INVALID_JSON: call.invalid }));
    }
    if (!tool) return finish('error', `There is no tool named ${call.name}`);
    const problem = invalidInput(tool, call.input);
    if (problem) return finish('error', `Invalid input: ${problem}`);
    if (signal.aborted) return finish('denied', 'The user stopped the agent before this call ran.');

    if (tool.needsApproval) {
      item = { ...item, status: 'approval' };
      this.put(item);
      const allowed = await new Promise<boolean>((resolve) => {
        this.approvals.set(item.id, resolve);
      });
      this.approvals.delete(item.id);
      if (!allowed) return finish('denied', 'The user denied this call.');
      item = { ...item, status: 'running' };
      this.put(item);
    } else {
      this.put(item);
    }
    try {
      return finish('done', await tool.run(call.input, signal));
    } catch (error) {
      return finish('error', (error as Error).message);
    }
  }
}
