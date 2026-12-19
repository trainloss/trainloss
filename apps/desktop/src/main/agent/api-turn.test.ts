import { describe, expect, it, vi } from 'vitest';
import type { AgentItem } from '@shared/agent';
import { runApiTurn, type ApiTurnOptions } from './api-turn';
import type { ToolItem } from './backend';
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

function reply(text: string, calls: ToolCall[] = [], usage?: number): TurnResult {
  return {
    turn: { role: 'assistant', format: 'openai', model: 'm', text, calls, native: { text } },
    stop: calls.length ? 'tools' : 'end',
    model: 'm',
    ...(usage === undefined ? {} : { usage }),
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

function setup(
  provider: Provider,
  tools: Tool[],
  approve: (item: ToolItem) => Promise<boolean> = async () => true,
) {
  const items = new Map<string, AgentItem>();
  const history: Turn[] = [{ role: 'user', text: 'Hi' }];
  const controller = new AbortController();
  const options: ApiTurnOptions = {
    provider,
    model: 'm',
    system: 'system',
    history,
    tools,
    signal: controller.signal,
    sink: { put: (item) => items.set(item.id, item), approve },
    describeError: () => null,
  };
  const list = () => [...items.values()];
  const toolItems = () => list().filter((item): item is ToolItem => item.kind === 'tool');
  return { options, history, controller, list, toolItems };
}

describe('runApiTurn', () => {
  it('runs read-only tools without asking and returns results to the provider', async () => {
    const read = tool('read_file', false);
    const approve = vi.fn(async () => true);
    const { provider, seen } = scripted([
      () => reply('Reading', [{ id: 'c1', name: 'read_file', input: { path: 'a.py' } }]),
      () => reply('Done', [], 1234),
    ]);
    const { options, list } = setup(provider, [read], approve);
    const report = await runApiTurn(options);

    expect(read.run).toHaveBeenCalledOnce();
    expect(approve).not.toHaveBeenCalled();
    expect(seen[1]!.at(-1)).toEqual({
      role: 'tools',
      results: [{ id: 'c1', output: 'read_file ran', isError: false }],
    });
    expect(list().map((item) => item.kind)).toEqual(['assistant', 'tool', 'assistant']);
    expect(report).toMatchObject({ error: null, usage: 1234 });
  });

  it('reports a denied call to the model', async () => {
    const write = tool('write_file', true);
    const { provider, seen } = scripted([
      () => reply('', [{ id: 'c1', name: 'write_file', input: { path: 'a.py' } }]),
      () => reply('Understood'),
    ]);
    const { options, toolItems } = setup(provider, [write], async () => false);
    await runApiTurn(options);

    expect(write.run).not.toHaveBeenCalled();
    expect(toolItems()[0]!.status).toBe('denied');
    expect(seen[1]!.at(-1)).toMatchObject({
      role: 'tools',
      results: [{ id: 'c1', isError: true }],
    });
  });

  it('runs an approved call after showing it for approval', async () => {
    const write = tool('write_file', true);
    const statuses: string[] = [];
    const { provider } = scripted([
      () => reply('', [{ id: 'c1', name: 'write_file', input: { path: 'a.py' } }]),
      () => reply('Written'),
    ]);
    const { options, toolItems } = setup(provider, [write], async (item) => {
      statuses.push(item.status);
      return true;
    });
    await runApiTurn(options);
    expect(statuses).toEqual(['approval']);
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
    const { options } = setup(provider, [read]);
    await runApiTurn(options);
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

  it('answers open tool calls when the model declines, so the history stays valid', async () => {
    const read = tool('read_file', false);
    const refusal: TurnResult = {
      ...reply('', [{ id: 'c1', name: 'read_file', input: { path: 'a' } }]),
      stop: 'refusal',
    };
    const { provider } = scripted([() => refusal]);
    const { options, history } = setup(provider, [read]);
    const report = await runApiTurn(options);
    expect(read.run).not.toHaveBeenCalled();
    expect(report.error).toBe('The model declined this request');
    expect(history.map((turn) => turn.role)).toEqual(['user', 'assistant', 'tools']);
  });

  it('ends quietly when stopped during an approval', async () => {
    const write = tool('write_file', true);
    const { provider } = scripted([
      () => reply('', [{ id: 'c1', name: 'write_file', input: { path: 'a' } }]),
    ]);
    let stop = () => undefined as void;
    const { options, controller } = setup(provider, [write], async () => {
      stop();
      return false;
    });
    stop = () => controller.abort();
    const report = await runApiTurn(options);
    expect(write.run).not.toHaveBeenCalled();
    expect(report.error).toBeNull();
  });

  it('shows provider errors and marks setup errors', async () => {
    const failing = (error: Error): Provider => ({
      turn: async () => {
        throw error;
      },
    });
    expect((await runApiTurn(setup(failing(new Error('Network down')), []).options)).error).toBe(
      'Network down',
    );
    const report = await runApiTurn(setup(failing(new SetupError('No API key')), []).options);
    expect(report).toMatchObject({ error: 'No API key', setup: true });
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
    const { options, list } = setup(provider, []);
    await runApiTurn(options);
    expect(list().filter((item) => item.kind === 'assistant')).toMatchObject([{ text: 'Hello' }]);
  });
});
