import type OpenAI from 'openai';
import { describe, expect, it } from 'vitest';
import { ChunkAccumulator, toChatMessages } from './openai';
import type { Turn } from './types';

function chunk(
  delta: Record<string, unknown>,
  finish: string | null = null,
): OpenAI.Chat.ChatCompletionChunk {
  return {
    id: 'c',
    object: 'chat.completion.chunk',
    created: 0,
    model: 'gpt-test',
    choices: [{ index: 0, delta, finish_reason: finish, logprobs: null }],
  } as OpenAI.Chat.ChatCompletionChunk;
}

describe('ChunkAccumulator', () => {
  it('joins text and streamed tool arguments', () => {
    const acc = new ChunkAccumulator();
    acc.add(chunk({ content: 'Let me ' }));
    acc.add(chunk({ content: 'look.' }));
    acc.add(
      chunk({
        tool_calls: [
          {
            index: 0,
            id: 'call_a',
            type: 'function',
            function: { name: 'read_file', arguments: '{"pa' },
          },
        ],
      }),
    );
    acc.add(chunk({ tool_calls: [{ index: 0, function: { arguments: 'th":"a.py"}' } }] }));
    acc.add(
      chunk({
        tool_calls: [
          {
            index: 1,
            id: 'call_b',
            type: 'function',
            function: { name: 'list_files', arguments: '' },
          },
        ],
      }),
    );
    acc.add(chunk({}, 'tool_calls'));

    expect(acc.text).toBe('Let me look.');
    expect(acc.finish).toBe('tool_calls');
    expect(acc.toolCalls()).toEqual([
      { id: 'call_a', name: 'read_file', input: { path: 'a.py' } },
      { id: 'call_b', name: 'list_files', input: {} },
    ]);
  });

  it('marks arguments that are not a JSON object as invalid', () => {
    const acc = new ChunkAccumulator();
    acc.add(
      chunk({
        tool_calls: [
          { index: 0, id: 'x', function: { name: 'read_file', arguments: '{"path": "a' } },
        ],
      }),
    );
    acc.add(
      chunk({
        tool_calls: [{ index: 1, id: 'y', function: { name: 'read_file', arguments: '[1]' } }],
      }),
    );
    expect(acc.toolCalls().map((call) => call.invalid)).toEqual(['{"path": "a', '[1]']);
  });

  it('keeps fields the server adds so they are sent back unchanged', () => {
    const acc = new ChunkAccumulator();
    acc.add(
      chunk({
        tool_calls: [
          {
            index: 0,
            id: 'g1',
            type: 'function',
            function: { name: 'list_files', arguments: '{}' },
            extra_content: { google: { thought_signature: 'abc' } },
          },
        ],
      }),
    );
    expect(acc.native()).toEqual({
      role: 'assistant',
      content: null,
      tool_calls: [
        {
          type: 'function',
          id: 'g1',
          function: { name: 'list_files', arguments: '{}' },
          extra_content: { google: { thought_signature: 'abc' } },
        },
      ],
    });
  });

  it('collects reasoning that compatible servers stream separately', () => {
    const acc = new ChunkAccumulator();
    expect(acc.add(chunk({ reasoning_content: 'hmm' }))).toEqual({ text: '', thinking: 'hmm' });
    expect(acc.thinking).toBe('hmm');
  });
});

describe('toChatMessages', () => {
  it('puts the system prompt first and gives each tool result its own message', () => {
    const native = {
      role: 'assistant',
      content: null,
      tool_calls: [
        { id: 'a', type: 'function', function: { name: 'list_files', arguments: '{}' } },
      ],
    };
    const history: Turn[] = [
      { role: 'user', text: 'hi' },
      {
        role: 'assistant',
        format: 'openai',
        model: 'm',
        text: '',
        calls: [{ id: 'a', name: 'list_files', input: {} }],
        native,
      },
      { role: 'tools', results: [{ id: 'a', output: 'x', isError: false }] },
    ];
    expect(toChatMessages('sys', history)).toEqual([
      { role: 'system', content: 'sys' },
      { role: 'user', content: 'hi' },
      native,
      { role: 'tool', tool_call_id: 'a', content: 'x' },
    ]);
  });

  it('converts Anthropic turns without their reasoning blocks', () => {
    const history: Turn[] = [
      {
        role: 'assistant',
        format: 'anthropic',
        model: 'claude',
        text: 'Reading',
        calls: [{ id: 'toolu_1', name: 'read_file', input: { path: 'a.py' } }],
        native: [{ type: 'thinking', thinking: 'secret', signature: 's' }],
      },
    ];
    expect(toChatMessages('sys', history)[1]).toEqual({
      role: 'assistant',
      content: 'Reading',
      tool_calls: [
        {
          id: 'toolu_1',
          type: 'function',
          function: { name: 'read_file', arguments: '{"path":"a.py"}' },
        },
      ],
    });
  });
});
