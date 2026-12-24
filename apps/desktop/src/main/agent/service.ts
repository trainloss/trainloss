import { randomUUID } from 'node:crypto';
import {
  AUTO_PERCENT,
  CONTEXT_CHOICES,
  contextLine,
  slashCommand,
  tokenCount,
  type AgentChoice,
  type AgentContext,
  type AgentItem,
  type AgentState,
  type AgentUpdate,
  type ContextChoice,
  type ContextSize,
  type ConversationMode,
  type ConversationSummary,
} from '@shared/agent';
import {
  noteSeen,
  type CompactReport,
  type OneShot,
  type ToolItem,
  type TurnOutcome,
  type TurnSink,
} from './backend';
import {
  newRecord,
  summaryOf,
  titleFrom,
  type ConversationRecord,
  type ConversationStore,
} from './conversations';
import { writeHandoff } from './handoff';

/** Streamed text is sent to the window at most this often. */
const FLUSH_MS = 50;

/** Where turns, compactions and handoffs run; the runner in the app, a fake in tests. */
export interface Backend {
  turn(
    record: ConversationRecord,
    items: AgentItem[],
    text: string,
    context: AgentContext,
    sink: TurnSink,
    signal: AbortSignal,
  ): Promise<TurnOutcome>;
  compact(
    record: ConversationRecord,
    items: AgentItem[],
    signal: AbortSignal,
  ): Promise<CompactReport & { context: ContextSize | null }>;
  oneShot(record: ConversationRecord, prompt: string, signal: AbortSignal): Promise<OneShot>;
}

export interface ServiceHooks {
  update(update: AgentUpdate): void;
  store: Pick<ConversationStore, 'list' | 'load' | 'save' | 'remove' | 'currentId' | 'setCurrent'>;
  /** The open project folder, or "" with none. */
  project(): string;
  mode(): Promise<{ mode: ConversationMode; askPercent: number }>;
  backend: Backend;
}

/** How full a conversation is, 0 to 1, when its window is known. */
export function share(context: ContextSize | null): number | null {
  if (!context?.window) return null;
  return context.tokens / context.window;
}

type HandoffCase =
  /** Auto, at the cap after a turn: no next prompt, and a failure leaves things as they are. */
  | 'after-turn'
  /** Auto, at the cap when a prompt arrives: a failure still starts a new conversation. */
  | 'before-prompt'
  /** The user asked, by /handoff or on the Ask card: a failure says so. */
  | 'asked';

/**
 * The agent's conversations in the open project. A project has one live conversation;
 * Settings > Agent > Auto conversations decides what happens as its context fills:
 * - Auto: once a turn leaves it past 45% of the window, the same connection writes a
 *   handoff and the next message opens a new conversation on it.
 * - Ask: a message that would go on past the user's threshold waits for them to choose
 *   Continue, Compact, New conversation or Hand off.
 * - Off: nothing happens by itself.
 * /new, /handoff, /compact and /context work in every mode.
 */
export class AgentService {
  private record: ConversationRecord | null = null;
  private project = '';
  private running = false;
  private status: string | null = null;
  private waiting: AgentState['waiting'] = null;
  private waitingContext: AgentContext = {};
  private earlier: AgentState['earlier'] = null;
  private choice: AgentChoice = { connectionId: null, model: '' };
  private controller: AbortController | null = null;
  private run: Promise<void> | null = null;
  private readonly approvals = new Map<string, (allow: boolean) => void>();
  private readonly pending = new Map<string, AgentItem>();
  private timer: NodeJS.Timeout | null = null;

  constructor(private readonly hooks: ServiceHooks) {}

  state(): AgentState {
    return {
      conversation: this.record && this.saved(this.record) ? summaryOf(this.record) : null,
      choice: this.current(),
      items: this.record?.items ?? [],
      running: this.running,
      status: this.status,
      waiting: this.waiting,
      earlier: this.earlier,
    };
  }

  /**
   * The connection and model the next message goes to. A conversation stays on the
   * connection it started on, also when another one becomes the default.
   */
  private current(): AgentChoice {
    const record = this.record;
    return record?.connectionId
      ? { connectionId: record.connectionId, model: record.model }
      : this.choice;
  }

  private saved(record: ConversationRecord): boolean {
    return record.items.length > 0 || record.standingText !== null;
  }

  private announce(): void {
    this.flush();
    this.hooks.update({ state: this.state() });
  }

  private ensure(): ConversationRecord {
    this.record ??= newRecord(this.project, { ...this.choice });
    return this.record;
  }

  private put(item: AgentItem, now = true): void {
    const record = this.ensure();
    const index = record.items.findIndex((existing) => existing.id === item.id);
    if (index === -1) record.items = [...record.items, item];
    else record.items = record.items.map((existing) => (existing.id === item.id ? item : existing));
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

  private notice(text: string, extra: { context?: ContextSize; picked?: string } = {}): void {
    this.put({ kind: 'notice', id: randomUUID(), text, ...extra });
  }

  private setStatus(status: string | null): void {
    this.status = status;
    this.flush();
    this.hooks.update({ status });
  }

  private async save(current = true): Promise<void> {
    const record = this.record;
    if (!record || !this.saved(record)) return;
    await this.hooks.store.save(record, { current });
    this.hooks.update({ conversation: summaryOf(record) });
  }

  /** Runs work that holds the conversation, as a turn does: Stop ends it. */
  private async exclusive(work: (signal: AbortSignal) => Promise<void>): Promise<void> {
    if (this.running) return;
    const controller = new AbortController();
    this.controller = controller;
    this.running = true;
    this.flush();
    this.hooks.update({ running: true });
    const run = (async () => {
      try {
        await work(controller.signal);
      } catch (error) {
        if (!controller.signal.aborted) {
          this.put({
            kind: 'error',
            id: randomUUID(),
            message: (error as Error).message ?? String(error),
          });
        }
      } finally {
        this.flush();
        this.controller = null;
        for (const resolve of this.approvals.values()) resolve(false);
        this.approvals.clear();
        if (this.status) this.setStatus(null);
        this.running = false;
        this.hooks.update({ running: false });
        await this.save().catch(() => undefined);
      }
    })();
    this.run = run;
    await run;
    this.run = null;
  }

  /** Shows the project's live conversation; called at launch and when the folder changes. */
  async load(): Promise<void> {
    this.stop();
    await this.run;
    this.project = this.hooks.project();
    const id = await this.hooks.store.currentId(this.project);
    const record = id ? await this.hooks.store.load(this.project, id) : null;
    this.record = record && !record.retired ? record : null;
    if (this.record)
      this.choice = { connectionId: this.record.connectionId, model: this.record.model };
    this.earlier = null;
    this.waiting = null;
    this.announce();
  }

  approve(id: string, allow: boolean): void {
    this.approvals.get(id)?.(allow);
  }

  private askApproval(item: ToolItem, signal: AbortSignal): Promise<boolean> {
    if (signal.aborted) return Promise.resolve(false);
    return new Promise((resolve) => {
      this.approvals.set(item.id, (allow) => {
        this.approvals.delete(item.id);
        resolve(allow);
      });
    });
  }

  /** Ends the run, or drops a message waiting at the Ask threshold. */
  stop(): void {
    this.controller?.abort();
    for (const resolve of this.approvals.values()) resolve(false);
    if (this.waiting) {
      this.waiting = null;
      this.hooks.update({ waiting: null });
    }
  }

  async send(text: string, context: AgentContext): Promise<void> {
    const message = text.trim();
    if (!message || this.running || this.waiting) return;
    const command = slashCommand(message);
    if (command) return this.command(command);
    await this.exclusive(async (signal) => {
      const { mode, askPercent } = await this.hooks.mode();
      const record = this.ensure();
      const full = record.items.length ? share(record.context) : null;
      if (mode === 'auto' && full !== null && full >= AUTO_PERCENT / 100) {
        await this.handOff(message, 'before-prompt', signal);
        if (signal.aborted) return;
      } else if (mode === 'ask' && full !== null && full >= askPercent / 100) {
        this.waiting = { text: message, context: record.context! };
        this.waitingContext = context;
        this.hooks.update({ waiting: this.waiting });
        return;
      }
      await this.turn(message, context, signal, mode);
    });
  }

  /** What the user picked for a message waiting at the Ask threshold. */
  async choose(choice: ContextChoice): Promise<void> {
    const waiting = this.waiting;
    if (!waiting || this.running) return;
    this.waiting = null;
    this.hooks.update({ waiting: null });
    const label = CONTEXT_CHOICES.find((entry) => entry.id === choice)?.label ?? choice;
    await this.exclusive(async (signal) => {
      this.notice('Context limit reached', { context: waiting.context, picked: label });
      if (choice === 'compact') await this.compact(signal);
      else if (choice === 'new') await this.rotate(null);
      else if (choice === 'handoff') await this.handOff(null, 'asked', signal);
      if (signal.aborted) return;
      await this.turn(waiting.text, this.waitingContext, signal, 'ask');
    });
  }

  private async turn(
    message: string,
    context: AgentContext,
    signal: AbortSignal,
    mode: ConversationMode,
  ): Promise<void> {
    const record = this.ensure();
    const before = [...record.items];
    if (!record.items.some((item) => item.kind === 'user')) record.title = titleFrom(message);
    const papers = context.references?.map((reference) => reference.title) ?? [];
    this.put({
      kind: 'user',
      id: randomUUID(),
      text: message,
      ...(papers.length ? { papers } : {}),
    });
    record.updatedAt = new Date().toISOString();
    await this.save();
    const sink: TurnSink = {
      put: (item, now) => this.put(item, now),
      approve: (item) => this.askApproval(item, signal),
    };
    const outcome = await this.hooks.backend.turn(record, before, message, context, sink, signal);
    this.flush();
    if (outcome.connectionId) record.connectionId = outcome.connectionId;
    this.hooks.update({ choice: this.current() });
    if (outcome.context) record.context = outcome.context;
    record.updatedAt = new Date().toISOString();
    noteSeen(record, outcome, record.items.length);
    if (outcome.error) {
      this.put({
        kind: 'error',
        id: randomUUID(),
        message: outcome.error,
        ...(outcome.setup ? { action: 'settings' as const } : {}),
      });
    }
    await this.save();
    if (mode !== 'auto' || outcome.error || signal.aborted) return;
    const full = share(record.context);
    if (full !== null && full >= AUTO_PERCENT / 100) await this.handOff(null, 'after-turn', signal);
  }

  /**
   * Has the connection write a handoff and opens a new conversation on it. With a next
   * prompt the model also judges whether the work carries; without one it always does.
   */
  private async handOff(
    nextPrompt: string | null,
    why: HandoffCase,
    signal: AbortSignal,
  ): Promise<boolean> {
    const record = this.record;
    if (!record || !record.items.some((item) => item.kind === 'user')) return false;
    this.setStatus('Preparing handoff…');
    const result = await writeHandoff({
      items: record.items,
      standingText: record.standingText,
      nextPrompt,
      ask: (prompt) => this.hooks.backend.oneShot(record, prompt, signal),
    });
    this.setStatus(null);
    if (signal.aborted) return false;
    if (result.error !== null) {
      if (why === 'after-turn') return false;
      if (why === 'before-prompt') {
        await this.rotate(null);
        this.notice(`Started a new conversation without a handoff: ${result.error}`);
        return true;
      }
      this.notice(`The handoff could not be written: ${result.error}`);
      return false;
    }
    await this.rotate(result.text);
    return true;
  }

  /** Retires the live conversation and opens a new one on `standingText`. */
  private async rotate(standingText: string | null, choice = this.current()): Promise<void> {
    const old = this.record;
    if (old && this.saved(old)) {
      old.retired = true;
      await this.hooks.store.save(old, { current: false });
      this.earlier = { title: old.title, items: old.items };
    }
    const text = standingText;
    this.record = newRecord(this.project, {
      ...choice,
      // Until its first message names it.
      ...(text && old ? { title: `Continued from ${old.title}` } : {}),
      standingText: text,
      previousId: text && old ? old.id : null,
      previousTitle: text && old ? old.title : null,
    });
    if (text) await this.hooks.store.save(this.record, { current: true });
    else await this.hooks.store.setCurrent(this.project, null);
    this.announce();
  }

  private async compact(signal: AbortSignal): Promise<void> {
    const record = this.ensure();
    this.setStatus('Compacting…');
    const report = await this.hooks.backend.compact(record, record.items, signal);
    this.setStatus(null);
    if (signal.aborted) return;
    if (report.error) {
      this.notice(`Could not compact this conversation: ${report.error}`);
      return;
    }
    if (report.context) record.context = report.context;
    const text =
      report.before !== null && report.after !== null
        ? `Compacted from ${tokenCount(report.before)} to ${tokenCount(report.after)} tokens`
        : 'Compacted this conversation';
    this.notice(text, record.context ? { context: record.context } : {});
    await this.save();
  }

  private async command(command: 'new' | 'handoff' | 'compact' | 'context'): Promise<void> {
    const record = this.record;
    const started = Boolean(record?.items.some((item) => item.kind === 'user'));
    if (command === 'new') {
      await this.newConversation();
    } else if (command === 'context') {
      const size = record?.context ?? null;
      this.notice(
        size ? `Context: ${contextLine(size)}` : 'The context size shows after the first reply',
        size ? { context: size } : {},
      );
      await this.save();
    } else if (!started) {
      this.notice(command === 'handoff' ? 'Nothing to hand off yet' : 'Nothing to compact yet');
    } else if (command === 'handoff') {
      await this.exclusive((signal) => this.handOff(null, 'asked', signal).then(() => undefined));
    } else {
      await this.exclusive((signal) => this.compact(signal));
    }
  }

  /** /new and the New conversation button: the next message starts with nothing carried. */
  async newConversation(): Promise<void> {
    if (this.running) return;
    this.stop();
    if (!this.record || !this.saved(this.record)) {
      this.earlier = null;
      this.record = null;
      this.announce();
      return;
    }
    // On the connection picked in the panel, or else on the default one.
    await this.rotate(null, this.choice);
  }

  /** Starts a new conversation that carries the work over, as /handoff does. */
  async handoffNow(): Promise<void> {
    await this.command('handoff');
  }

  async list(): Promise<ConversationSummary[]> {
    return this.hooks.store.list(this.project);
  }

  /** Makes an earlier conversation the live one again. */
  async open(id: string): Promise<void> {
    if (this.running || this.waiting) return;
    if (this.record?.id === id) return;
    const record = await this.hooks.store.load(this.project, id);
    if (!record) return;
    record.retired = false;
    this.record = record;
    this.choice = { connectionId: record.connectionId, model: record.model };
    this.earlier = null;
    await this.hooks.store.save(record, { current: true });
    this.announce();
  }

  async remove(id: string): Promise<void> {
    if (this.record?.id === id && (this.running || this.waiting)) return;
    await this.hooks.store.remove(this.project, id);
    if (this.record?.id === id) {
      this.record = null;
      this.earlier = null;
      this.announce();
    }
  }

  /** The connection and model for the next message, from the composer's picker. */
  async setChoice(choice: AgentChoice): Promise<void> {
    if (this.running) return;
    this.choice = { connectionId: choice.connectionId, model: choice.model.trim() };
    const record = this.record;
    if (record) {
      const moved = record.connectionId !== this.choice.connectionId;
      record.connectionId = this.choice.connectionId;
      record.model = this.choice.model;
      // A size measured on another connection says nothing about the next one.
      if (moved) record.context = null;
      await this.save();
    }
    this.hooks.update({ choice: this.choice });
  }
}
