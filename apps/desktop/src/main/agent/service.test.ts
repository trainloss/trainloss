import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { AgentUpdate, ContextSize, ConversationMode } from '@shared/agent';
import type { TurnOutcome } from './backend';
import { ConversationStore } from './conversations';
import { RULES_HEADING } from './handoff';
import { AgentService, type Backend } from './service';

let folder: string;
beforeEach(async () => {
  folder = await mkdtemp(join(tmpdir(), 'trainloss-conversations-'));
});
afterEach(async () => {
  await rm(folder, { recursive: true, force: true });
});

const HANDOFF =
  'RELATED: yes\nRULES:\nalways use pytest\nCONTEXT:\nThe model trains; evaluation is next.';

interface Fake {
  /** The size each turn reports, in order. */
  sizes: (ContextSize | null)[];
  handoff: { text: string; error: string | null };
  compact: { before: number | null; after: number | null; error: string | null };
  turns: {
    conversation: string;
    text: string;
    standing: string | null;
    connection: string | null;
  }[];
  /** The connection a conversation without one runs on. */
  fallback: string;
  prompts: string[];
  approve?: boolean;
}

function setup(mode: ConversationMode = 'auto', askPercent = 45) {
  const fake: Fake = {
    sizes: [],
    handoff: { text: HANDOFF, error: null },
    compact: { before: 90_000, after: 4_000, error: null },
    turns: [],
    prompts: [],
    fallback: 'c1',
  };
  const updates: AgentUpdate[] = [];
  const store = new ConversationStore(folder);
  const backend: Backend = {
    async turn(record, _items, text, _context, sink, signal): Promise<TurnOutcome> {
      const connectionId = record.connectionId ?? fake.fallback;
      fake.turns.push({
        conversation: record.id,
        text,
        standing: record.standingText,
        connection: connectionId,
      });
      if (fake.approve !== undefined) {
        const tool = {
          kind: 'tool' as const,
          id: `t${fake.turns.length}`,
          name: 'Bash',
          subject: 'ls',
          input: {},
          status: 'approval' as const,
          output: '',
        };
        sink.put(tool);
        const allowed = await sink.approve(tool);
        sink.put({ ...tool, status: allowed ? 'done' : 'denied' });
      }
      if (signal.aborted)
        return {
          connectionId,
          api: true,
          model: 'm',
          context: null,
          error: null,
          setup: false,
        };
      sink.put({
        kind: 'assistant',
        id: `a${fake.turns.length}`,
        text: `Reply to ${text}`,
        thinking: '',
        model: 'm',
      });
      return {
        connectionId,
        api: true,
        model: 'm',
        context: fake.sizes.shift() ?? null,
        error: null,
        setup: false,
      };
    },
    async compact() {
      return {
        ...fake.compact,
        context: fake.compact.after ? { tokens: fake.compact.after, window: 100_000 } : null,
      };
    },
    async oneShot(_record, prompt) {
      fake.prompts.push(prompt);
      return fake.handoff;
    },
  };
  const service = new AgentService({
    update: (update) => updates.push(update),
    store,
    project: () => 'C:/projects/tiny-gpt',
    mode: async () => ({ mode, askPercent }),
    backend,
  });
  return { service, fake, store, updates };
}

const size = (tokens: number): ContextSize => ({ tokens, window: 100_000 });

describe('AgentService', () => {
  it('keeps a conversation going below the limit and saves it as the live one', async () => {
    const { service, fake, store } = setup();
    await service.load();
    fake.sizes = [size(10_000), size(20_000)];
    await service.send('Add a training loop', {});
    await service.send('Now add logging', {});
    const state = service.state();
    expect(fake.turns.map((turn) => turn.conversation)).toEqual([
      state.conversation!.id,
      state.conversation!.id,
    ]);
    expect(state.conversation).toMatchObject({
      title: 'Add a training loop',
      turns: 2,
      context: size(20_000),
    });
    expect(await store.currentId('C:/projects/tiny-gpt')).toBe(state.conversation!.id);
  });

  it('Auto hands off once a turn passes 45% and the next message opens the new conversation', async () => {
    const { service, fake, store } = setup('auto');
    await service.load();
    fake.sizes = [size(50_000), size(5_000)];
    await service.send('Train the model, always use pytest', {});
    const first = fake.turns[0]!.conversation;
    // The handoff ran after the turn, with no next prompt to judge.
    expect(fake.prompts).toHaveLength(1);
    expect(fake.prompts[0]).toContain('RELATED: always yes.');
    const state = service.state();
    expect(state.conversation!.id).not.toBe(first);
    expect(state.conversation!.previousId).toBe(first);
    expect(state.earlier!.items.map((item) => item.kind)).toEqual(['user', 'assistant']);

    await service.send('Evaluate it', {});
    const second = fake.turns[1]!;
    expect(second.conversation).toBe(state.conversation!.id);
    expect(second.standing).toContain('The model trains; evaluation is next.');
    expect(second.standing).toContain(`${RULES_HEADING}\n- always use pytest`);
    const list = await store.list('C:/projects/tiny-gpt');
    expect(list.find((entry) => entry.id === first)!.retired).toBe(true);
  });

  it('Auto tries again when the next message arrives if the handoff after the turn failed', async () => {
    const { service, fake } = setup('auto');
    await service.load();
    fake.sizes = [size(60_000)];
    fake.handoff = { text: '', error: 'Rate limited' };
    await service.send('one', {});
    const first = service.state().conversation!.id;
    expect(service.state().conversation!.id).toBe(first);

    fake.handoff = { text: HANDOFF, error: null };
    await service.send('two', {});
    expect(fake.prompts[1]).toContain('The next message:\ntwo');
    expect(fake.turns[1]!.conversation).not.toBe(first);
  });

  it('Auto still opens a new conversation when the handoff fails as a message arrives', async () => {
    const { service, fake } = setup('auto');
    await service.load();
    fake.sizes = [size(60_000)];
    fake.handoff = { text: '', error: 'Rate limited' };
    await service.send('one', {});
    await service.send('two', {});
    expect(fake.turns[1]!.conversation).not.toBe(fake.turns[0]!.conversation);
    expect(fake.turns[1]!.standing).toBeNull();
    expect(service.state().items.at(-1)).toMatchObject({ kind: 'assistant' });
    expect(
      service
        .state()
        .items.some((item) => item.kind === 'notice' && /without a handoff/.test(item.text)),
    ).toBe(true);
  });

  it('Ask holds a message at the threshold until the user picks Continue', async () => {
    const { service, fake } = setup('ask', 30);
    await service.load();
    fake.sizes = [size(40_000), size(41_000)];
    await service.send('one', {});
    await service.send('two', {});
    expect(fake.turns).toHaveLength(1);
    expect(service.state().waiting).toEqual({ text: 'two', context: size(40_000) });
    await service.choose('continue');
    expect(fake.turns.map((turn) => turn.text)).toEqual(['one', 'two']);
    expect(fake.turns[1]!.conversation).toBe(fake.turns[0]!.conversation);
    expect(service.state().items.find((item) => item.kind === 'notice')).toMatchObject({
      text: 'Context limit reached',
      picked: 'Continue',
    });
    // Still past the threshold, so the next message asks again.
    await service.send('three', {});
    expect(service.state().waiting?.text).toBe('three');
  });

  it('Ask: Compact shrinks the conversation first, Hand off and New start another', async () => {
    const { service, fake } = setup('ask', 30);
    await service.load();
    fake.sizes = [size(40_000), size(5_000), size(40_000), size(1_000)];
    await service.send('one', {});
    await service.send('two', {});
    await service.choose('compact');
    expect(
      service
        .state()
        .items.some(
          (item) => item.kind === 'notice' && item.text === 'Compacted from 90k to 4k tokens',
        ),
    ).toBe(true);
    expect(fake.turns[1]!.conversation).toBe(fake.turns[0]!.conversation);

    // 5k now: below the threshold.
    await service.send('three', {});
    expect(service.state().waiting).toBeNull();
    await service.send('four', {});
    await service.choose('handoff');
    expect(fake.turns[3]!.conversation).not.toBe(fake.turns[0]!.conversation);
    expect(fake.turns[3]!.standing).toContain('evaluation is next');
  });

  it('Ask: New conversation carries nothing over', async () => {
    const { service, fake } = setup('ask', 30);
    await service.load();
    fake.sizes = [size(40_000)];
    await service.send('one', {});
    await service.send('two', {});
    await service.choose('new');
    expect(fake.turns[1]!.conversation).not.toBe(fake.turns[0]!.conversation);
    expect(fake.turns[1]!.standing).toBeNull();
    expect(fake.prompts).toHaveLength(0);
  });

  it('Stop drops a message waiting at the threshold', async () => {
    const { service, fake } = setup('ask', 30);
    await service.load();
    fake.sizes = [size(40_000)];
    await service.send('one', {});
    await service.send('two', {});
    service.stop();
    expect(service.state().waiting).toBeNull();
    await service.choose('continue');
    expect(fake.turns).toHaveLength(1);
  });

  it('Off never acts by itself; the commands still work', async () => {
    const { service, fake } = setup('off');
    await service.load();
    fake.sizes = [size(90_000), size(95_000)];
    await service.send('one', {});
    await service.send('two', {});
    expect(fake.turns[1]!.conversation).toBe(fake.turns[0]!.conversation);
    expect(fake.prompts).toHaveLength(0);

    await service.send('/context', {});
    expect(service.state().items.at(-1)).toMatchObject({
      kind: 'notice',
      text: 'Context: 95k of 100k tokens (95%)',
    });
    await service.send('/compact', {});
    expect(service.state().conversation!.context).toEqual(size(4_000));
    await service.send('/handoff', {});
    expect(service.state().conversation!.standingText).toContain('evaluation is next');
    await service.send('/clear', {});
    expect(service.state().conversation).toBeNull();
    expect(service.state().items).toEqual([]);
  });

  it('a handoff the user asked for that fails says so and keeps the conversation', async () => {
    const { service, fake } = setup('off');
    await service.load();
    await service.send('one', {});
    const id = service.state().conversation!.id;
    fake.handoff = { text: '', error: 'Signed out' };
    await service.send('/handoff', {});
    expect(service.state().conversation!.id).toBe(id);
    expect(service.state().items.at(-1)).toMatchObject({
      kind: 'notice',
      text: 'The handoff could not be written: Signed out',
    });
  });

  it('waits for approvals and denies them on Stop', async () => {
    const { service, fake } = setup('off');
    await service.load();
    fake.approve = true;
    const done = service.send('list files', {});
    for (let i = 0; i < 50 && !service.state().items.some((item) => item.kind === 'tool'); i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 1));
    }
    service.stop();
    await done;
    expect(service.state().items.find((item) => item.kind === 'tool')).toMatchObject({
      status: 'denied',
    });
    expect(service.state().running).toBe(false);
  });

  it('reopens an earlier conversation and loads the live one at launch', async () => {
    const { service, fake } = setup('off');
    await service.load();
    await service.send('first', {});
    const first = service.state().conversation!.id;
    await service.newConversation();
    await service.send('second', {});
    expect((await service.list()).map((entry) => entry.title)).toEqual(['second', 'first']);

    await service.open(first);
    expect(service.state().items[0]).toMatchObject({ kind: 'user', text: 'first' });
    const again = setup('off');
    await again.service.load();
    expect(again.service.state().conversation!.id).toBe(first);
    expect(fake.turns).toHaveLength(2);
  });

  it('names the connection a conversation is on after another becomes the default', async () => {
    const { service, fake, updates } = setup('off');
    await service.load();
    await service.send('one', {});
    fake.fallback = 'c2';
    expect(service.state().choice).toEqual({ connectionId: 'c1', model: '' });
    expect(updates.findLast((update) => update.choice)?.choice?.connectionId).toBe('c1');
    await service.send('two', {});
    // A new one starts on the default, which null stands for.
    await service.newConversation();
    expect(service.state().choice.connectionId).toBeNull();
    await service.send('three', {});
    expect(service.state().choice.connectionId).toBe('c2');
    expect(fake.turns.map((turn) => turn.connection)).toEqual(['c1', 'c1', 'c2']);
  });

  it('starts a new conversation on the connection picked in the panel', async () => {
    const { service, fake } = setup('off');
    await service.load();
    await service.setChoice({ connectionId: 'c3', model: 'big' });
    await service.send('one', {});
    await service.newConversation();
    expect(service.state().choice).toEqual({ connectionId: 'c3', model: 'big' });
    await service.send('two', {});
    expect(fake.turns.map((turn) => turn.connection)).toEqual(['c3', 'c3']);
  });

  it('hands off to a conversation on the same connection, whatever the default is', async () => {
    const { service, fake } = setup('off');
    await service.load();
    await service.send('one', {});
    fake.fallback = 'c2';
    await service.send('/handoff', {});
    await service.send('two', {});
    expect(fake.turns.map((turn) => turn.connection)).toEqual(['c1', 'c1']);
  });

  it('forgets the measured size when the conversation moves to another connection', async () => {
    const { service, fake } = setup('auto');
    await service.load();
    fake.sizes = [size(40_000)];
    await service.send('one', {});
    await service.setChoice({ connectionId: 'c2', model: 'gpt' });
    expect(service.state().conversation!.context).toBeNull();
    expect(service.state().choice).toEqual({ connectionId: 'c2', model: 'gpt' });
  });
});
