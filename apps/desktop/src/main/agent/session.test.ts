import { describe, expect, it, vi } from 'vitest';
import type { AgentItem, AgentUpdate } from '@shared/agent';
import { AgentSession } from './session';
import {
  SetupError,
  type Provider,
  type Tool,
  type ToolCall,
  type Turn,
  type TurnRequest,
  type TurnResult,
} from './types';

function tool(name: string, needsApproval: boolean, run = vi.fn(async () => `${name} ran`)): Tool {
  return {
    name,
    description: '',
    schema: {
      type: 'object',
      properties: { path: { type: 'string', description: '' } },
      required: ['path'],
      additionalProperties: false,
    },
    needsApproval,
    subject: 'path',
    run,
  };
}

function reply(text: string, calls: ToolCall[] = []): TurnResult {
  return {
    turn: { role: 'assistant', format: 'openai', model: 'm', text, calls, native: { text } },
    stop: calls.length ? 'tools' : 'end',
    model: 'm',
  };
}

/** A provider that plays back scripted turns and records the history it was sent. */
function scripted(turns: ((request: TurnRequest) => TurnResult | Promise<TurnResult>)[]) {
  const seen: Turn[][] = [];
  const provider: Provider = {
    async turn(request) {
      seen.push([...request.history]);
      const next = turns.shift();
      if (!next) throw new Error('No more turns');
      return next(request);
    },
  };
  return { provider, seen };
}

function setup(provider: Provider, tools: Tool[]) {
  const updates: AgentUpdate[] = [];
  const session = new AgentSession({
    update: (update) => updates.push(update),
    tools,
    provider: async () => ({ provider, model: 'm' }),
    system: () => 'system',
    describeError: () => null,
  });
  const items = () => session.state().items;
  const toolItems = () =>
    items().filter((item): item is Extract<AgentItem, { kind: 'tool' }> => item.kind === 'tool');
  return { session, updates, items, toolItems };
}

async function until(check: () => boolean): Promise<void> {
  for (let i = 0; i < 100 && !check(); i += 1)
    await new Promise((resolve) => setTimeout(resolve, 1));
  expect(check()).toBe(true);
}

describe('AgentSession', () => {
  it('runs read-only tools without asking and returns results to the provider', async () => {
    const read = tool('read_file', false);
    const { provider, seen } = scripted([
      () => reply('Reading', [{ id: 'c1', name: 'read_file', input: { path: 'a.py' } }]),
      () => reply('Done'),
    ]);
    const { session, items } = setup(provider, [read]);
    await session.send('What is in a.py?', { activeFile: 'a.py' });

    expect(read.run).toHaveBeenCalledOnce();
    expect(seen[0]![0]).toEqual({ role: 'user', text: 'Open file: a.py\n\nWhat is in a.py?' });
    expect(seen[1]!.at(-1)).toEqual({
      role: 'tools',
      results: [{ id: 'c1', output: 'read_file ran', isError: false }],
    });
    expect(items().map((item) => item.kind)).toEqual(['user', 'assistant', 'tool', 'assistant']);
    expect(session.state().running).toBe(false);
  });

  it('waits for approval and reports a denied call to the model', async () => {
    const write = tool('write_file', true);
    const { provider, seen } = scripted([
      () => reply('', [{ id: 'c1', name: 'write_file', input: { path: 'a.py' } }]),
      () => reply('Understood'),
    ]);
    const { session, toolItems } = setup(provider, [write]);
    const done = session.send('Write a.py', {});
    await until(() => toolItems()[0]?.status === 'approval');
    session.approve(toolItems()[0]!.id, false);
    await done;

    expect(write.run).not.toHaveBeenCalled();
    expect(toolItems()[0]!.status).toBe('denied');
    expect(seen[1]!.at(-1)).toMatchObject({
      role: 'tools',
      results: [{ id: 'c1', isError: true }],
    });
  });

  it('runs an approved call', async () => {
    const write = tool('write_file', true);
    const { provider } = scripted([
      () => reply('', [{ id: 'c1', name: 'write_file', input: { path: 'a.py' } }]),
      () => reply('Written'),
    ]);
    const { session, toolItems } = setup(provider, [write]);
    const done = session.send('Write a.py', {});
    await until(() => toolItems()[0]?.status === 'approval');
    session.approve(toolItems()[0]!.id, true);
    await done;
    expect(write.run).toHaveBeenCalledOnce();
    expect(toolItems()[0]!.status).toBe('done');
  });

  it('returns invalid input to the model without running the tool', async () => {
    const read = tool('read_file', false);
    const { provider, seen } = scripted([
      () =>
        reply('', [
          { id: 'c1', name: 'read_file', input: {} },
          { id: 'c2', name: 'read_file', input: {}, invalid: '{"path": "a' },
          { id: 'c3', name: 'delete_all', input: { path: '.' } },
        ]),
      () => reply('Sorry'),
    ]);
    const { session } = setup(provider, [read]);
    await session.send('Read', {});
    expect(read.run).not.toHaveBeenCalled();
    expect(seen[1]!.at(-1)).toEqual({
      role: 'tools',
      results: [
        { id: 'c1', output: 'Invalid input: Missing path', isError: true },
        { id: 'c2', output: '{"INVALID_JSON":"{\\"path\\": \\"a"}', isError: true },
        { id: 'c3', output: 'There is no tool named delete_all', isError: true },
      ],
    });
  });

  it('answers open tool calls when the model declines, so the next request is valid', async () => {
    const read = tool('read_file', false);
    const refusal: TurnResult = {
      ...reply('', [{ id: 'c1', name: 'read_file', input: { path: 'a' } }]),
      stop: 'refusal',
    };
    const { provider, seen } = scripted([() => refusal, () => reply('Hello')]);
    const { session, items } = setup(provider, [read]);
    await session.send('First', {});
    expect(read.run).not.toHaveBeenCalled();
    expect(items().at(-1)).toMatchObject({
      kind: 'error',
      message: 'The model declined this request',
    });

    await session.send('Second', {});
    expect(seen[1]!.map((turn) => turn.role)).toEqual(['user', 'assistant', 'tools', 'user']);
  });

  it('stops a pending approval and ends the run', async () => {
    const write = tool('write_file', true);
    const { provider } = scripted([
      () => reply('', [{ id: 'c1', name: 'write_file', input: { path: 'a' } }]),
    ]);
    const { session, toolItems } = setup(provider, [write]);
    const done = session.send('Write', {});
    await until(() => toolItems()[0]?.status === 'approval');
    session.stop();
    await done;
    expect(write.run).not.toHaveBeenCalled();
    expect(session.state().running).toBe(false);
  });

  it('shows provider errors', async () => {
    const provider: Provider = {
      turn: async () => {
        throw new Error('Network down');
      },
    };
    const { session, items } = setup(provider, []);
    await session.send('Hi', {});
    expect(items().at(-1)).toMatchObject({ kind: 'error', message: 'Network down' });
  });

  it('offers settings for setup errors', async () => {
    const provider: Provider = {
      turn: async () => {
        throw new SetupError('No API key for Anthropic');
      },
    };
    const { session, items } = setup(provider, []);
    await session.send('Hi', {});
    expect(items().at(-1)).toMatchObject({
      kind: 'error',
      message: 'No API key for Anthropic',
      action: 'settings',
    });
  });

  it('streams text into one assistant item and clears it on a restart', async () => {
    const { provider } = scripted([
      (request) => {
        request.onText('bro');
        request.onRestart();
        request.onText('Hello');
        return reply('Hello');
      },
    ]);
    const { session, items } = setup(provider, []);
    await session.send('Hi', {});
    expect(items().filter((item) => item.kind === 'assistant')).toMatchObject([{ text: 'Hello' }]);
  });

  it('clears the conversation', async () => {
    const { provider } = scripted([() => reply('Hello')]);
    const { session, updates } = setup(provider, []);
    await session.send('Hi', {});
    session.reset();
    expect(session.state().items).toEqual([]);
    expect(updates.at(-1)).toMatchObject({ reset: true, items: [] });
  });
});
