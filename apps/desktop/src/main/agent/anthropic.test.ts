import { createServer, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import type Anthropic from '@anthropic-ai/sdk';
import { afterEach, describe, expect, it } from 'vitest';
import {
  anthropicProvider,
  callsOf,
  capabilities,
  echoContent,
  toMessages,
  toolId,
} from './anthropic';
import type { Turn } from './types';

type Block = Anthropic.Beta.BetaContentBlock;

const thinking = (text: string) =>
  ({ type: 'thinking', thinking: text, signature: 'sig' }) as Block;
const text = (value: string) => ({ type: 'text', text: value, citations: null }) as Block;
const toolUse = (id: string, name = 'read_file') =>
  ({ type: 'tool_use', id, name, input: { path: 'a.py' } }) as Block;
const fallback = () =>
  ({
    type: 'fallback',
    from: { model: 'claude-opus-5-5' },
    to: { model: 'claude-opus-5' },
  }) as unknown as Block;

describe('capabilities', () => {
  it('enables adaptive thinking, effort and fallbacks for current models', () => {
    expect(capabilities('claude-opus-5-5')).toEqual({
      adaptive: true,
      effort: true,
      xhigh: true,
      fallbacks: true,
    });
  });

  it('limits effort on 4.6 models and sends nothing extra for older ones', () => {
    expect(capabilities('claude-sonnet-4-6')).toMatchObject({ adaptive: true, xhigh: false });
    expect(capabilities('claude-sonnet-4-5')).toEqual({
      adaptive: false,
      effort: false,
      xhigh: false,
      fallbacks: false,
    });
    expect(capabilities('claude-haiku-4-5').adaptive).toBe(false);
    expect(capabilities('my-proxy-model').adaptive).toBe(false);
  });

  it('uses fallbacks only for models that support them', () => {
    expect(capabilities('claude-opus-4-8').fallbacks).toBe(false);
    expect(capabilities('claude-fable-5-2').fallbacks).toBe(true);
  });
});

describe('fallback boundaries', () => {
  it('keeps content without a fallback block unchanged', () => {
    const content = [thinking('a'), text('b'), toolUse('t1')];
    expect(echoContent(content)).toBe(content);
    expect(callsOf(content).map((call) => call.id)).toEqual(['t1']);
  });

  it('drops reasoning and tool calls from before the last fallback', () => {
    const content = [
      thinking('declined'),
      text('partial'),
      toolUse('t1'),
      fallback(),
      thinking('b'),
      toolUse('t2'),
    ];
    expect(echoContent(content).map((block) => block.type)).toEqual([
      'text',
      'fallback',
      'thinking',
      'tool_use',
    ]);
    expect(callsOf(content).map((call) => call.id)).toEqual(['t2']);
  });
});

describe('toMessages', () => {
  it('sends Anthropic turns back unchanged and groups tool results', () => {
    const native = [thinking('x'), toolUse('toolu_1')];
    const history: Turn[] = [
      { role: 'user', text: 'Read a.py' },
      { role: 'assistant', format: 'anthropic', model: 'm', text: '', calls: [], native },
      {
        role: 'tools',
        results: [
          { id: 'toolu_1', output: 'print(1)', isError: false },
          { id: 'toolu_2', output: 'denied', isError: true },
        ],
      },
    ];
    const messages = toMessages(history);
    expect(messages).toHaveLength(3);
    expect(messages[1]).toEqual({ role: 'assistant', content: native });
    expect(messages[2]!.content).toEqual([
      { type: 'tool_result', tool_use_id: 'toolu_1', content: 'print(1)', is_error: false },
      { type: 'tool_result', tool_use_id: 'toolu_2', content: 'denied', is_error: true },
    ]);
  });

  it('converts turns from other providers to text and tool_use blocks', () => {
    const history: Turn[] = [
      { role: 'user', text: 'hi' },
      {
        role: 'assistant',
        format: 'openai',
        model: 'gpt',
        text: 'Looking',
        calls: [{ id: 'call.1', name: 'list_files', input: {} }],
        native: {},
      },
      { role: 'tools', results: [{ id: 'call.1', output: 'a.py', isError: false }] },
    ];
    const messages = toMessages(history);
    expect(messages[1]!.content).toEqual([
      { type: 'text', text: 'Looking' },
      { type: 'tool_use', id: 'call_1', name: 'list_files', input: {} },
    ]);
    expect(messages[2]!.content).toMatchObject([{ tool_use_id: 'call_1' }]);
  });
});

describe('a turn', () => {
  const servers: ReturnType<typeof createServer>[] = [];
  afterEach(() => {
    for (const server of servers.splice(0)) {
      server.closeAllConnections();
      server.close();
    }
  });

  /** The events of a reply with one block of text. */
  const reply = (value: string, stop: object) =>
    [
      {
        type: 'message_start',
        message: {
          id: 'msg_1',
          type: 'message',
          role: 'assistant',
          model: 'claude-opus-5-5',
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: 5, output_tokens: 1 },
        },
      },
      { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: value } },
      { type: 'content_block_stop', index: 0 },
      {
        type: 'message_delta',
        delta: { stop_sequence: null, ...stop },
        usage: { output_tokens: 3 },
      },
      { type: 'message_stop' },
    ].map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);

  /** Runs one turn against a server that answers each request with the next function. */
  const run = async (...answers: ((response: ServerResponse) => void)[]) => {
    let requests = 0;
    const server = createServer((request, response) => {
      request.resume();
      response.writeHead(200, { 'content-type': 'text/event-stream' });
      answers[Math.min(requests, answers.length - 1)]!(response);
      requests += 1;
    });
    servers.push(server);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const seen = { text: '', restarts: 0 };
    const result = anthropicProvider({
      apiKey: 'key',
      model: 'claude-opus-5-5',
      baseUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
      effort: 'high',
    }).turn({
      system: '',
      history: [{ role: 'user', text: 'hi' }],
      tools: [],
      signal: new AbortController().signal,
      onText: (delta) => (seen.text += delta),
      onThinking: () => undefined,
      onRestart: () => {
        seen.restarts += 1;
        seen.text = '';
      },
    });
    return { result, seen, requests: () => requests };
  };
  const whole = (value: string, stop: object) => (response: ServerResponse) => {
    response.end(reply(value, stop).join(''));
  };
  const cut = (response: ServerResponse) => {
    response.write(reply('Half a', { stop_reason: 'end_turn' }).slice(0, 3).join(''), () =>
      response.destroy(),
    );
  };

  it('asks again for a reply whose connection dropped', async () => {
    const { result, seen, requests } = await run(
      cut,
      whole('A reply', { stop_reason: 'end_turn' }),
    );
    expect(await result).toMatchObject({ stop: 'end', turn: { text: 'A reply' }, usage: 8 });
    expect(seen).toEqual({ text: 'A reply', restarts: 1 });
    expect(requests()).toBe(2);
  });

  it('gives up when the connection drops every time', async () => {
    const { result, seen, requests } = await run(cut);
    await expect(result).rejects.toThrow('Connection error');
    expect(seen.restarts).toBe(2);
    expect(requests()).toBe(3);
  });

  it('names the category of a refusal', async () => {
    const stop_details = { type: 'refusal', category: 'cyber', explanation: null };
    const { result } = await run(whole('I', { stop_reason: 'refusal', stop_details }));
    expect(await result).toMatchObject({ stop: 'refusal', detail: 'cyber' });
  });
});

describe('toolId', () => {
  it('replaces characters the API rejects', () => {
    expect(toolId('call:abc/1')).toBe('call_abc_1');
    expect(toolId('toolu_01AB-c')).toBe('toolu_01AB-c');
  });
});
