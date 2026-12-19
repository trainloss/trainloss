import { describe, expect, it, vi } from 'vitest';
import type { AgentItem } from '@shared/agent';
import {
  appToolArgs,
  ClaudeStream,
  permissionResponse,
  usageSize,
  userLine,
  windowOf,
} from './claude-code';

vi.mock('../process', () => ({ killTree: vi.fn() }));

function stream() {
  const items = new Map<string, AgentItem>();
  const parser = new ClaudeStream({ put: (item) => items.set(item.id, item) }, 'default');
  return { parser, items: () => [...items.values()] };
}

describe('Claude Code stream', () => {
  it('reads text, tool calls and results, and the size after the last call', () => {
    const { parser, items } = stream();
    parser.feed({ type: 'system', subtype: 'init', session_id: 's1', model: 'claude-opus-5-5' });
    parser.feed({
      type: 'assistant',
      session_id: 's1',
      message: {
        id: 'm1',
        model: 'claude-opus-5-5',
        content: [
          { type: 'text', text: 'Reading it.' },
          { type: 'tool_use', id: 't1', name: 'Read', input: { file_path: 'train.py' } },
        ],
        usage: {
          input_tokens: 10,
          cache_read_input_tokens: 20000,
          cache_creation_input_tokens: 500,
          output_tokens: 90,
        },
      },
      parent_tool_use_id: null,
    });
    parser.feed({
      type: 'user',
      message: {
        content: [
          { type: 'tool_result', tool_use_id: 't1', content: [{ type: 'text', text: 'print(1)' }] },
        ],
      },
      parent_tool_use_id: null,
    });
    parser.feed({
      type: 'result',
      subtype: 'success',
      result: 'Done',
      modelUsage: {
        'claude-haiku-4-5': { contextWindow: 200000 },
        'claude-opus-5-5': { contextWindow: 1000000 },
      },
    });

    expect(parser.sessionId).toBe('s1');
    expect(parser.context()).toEqual({ tokens: 20600, window: 1000000 });
    expect(items()).toMatchObject([
      { kind: 'assistant', text: 'Reading it.', model: 'claude-opus-5-5' },
      { kind: 'tool', name: 'Read', subject: 'train.py', status: 'done', output: 'print(1)' },
    ]);
    expect(parser.error).toBeNull();
  });

  it('skips subagent lines and turns a permission request into a call to approve', () => {
    const { parser, items } = stream();
    parser.feed({
      type: 'assistant',
      message: { id: 'sub', content: [{ type: 'text', text: 'inside a subagent' }] },
      parent_tool_use_id: 'task1',
    });
    const request = parser.feed({
      type: 'control_request',
      request_id: 'r1',
      request: {
        subtype: 'can_use_tool',
        tool_name: 'Bash',
        tool_use_id: 't2',
        input: { command: 'pip list' },
      },
    });
    expect(items()).toEqual([]);
    expect(request).toEqual({
      requestId: 'r1',
      toolName: 'Bash',
      toolUseId: 't2',
      input: { command: 'pip list' },
    });
  });

  it('marks a denied call and reads a failed result as signed out', () => {
    const { parser, items } = stream();
    parser.feed({
      type: 'assistant',
      message: {
        id: 'm',
        content: [{ type: 'tool_use', id: 't', name: 'Write', input: { file_path: 'a' } }],
      },
    });
    parser.markDenied('t');
    parser.feed({
      type: 'user',
      message: {
        content: [{ type: 'tool_result', tool_use_id: 't', is_error: true, content: 'denied' }],
      },
    });
    expect(items()[0]).toMatchObject({ status: 'denied' });
    parser.feed({
      type: 'result',
      subtype: 'success',
      is_error: true,
      result: 'Not logged in · Please run /login',
    });
    expect(parser.signedOut).toBe(true);
  });

  it('reads the sizes a compaction reports', () => {
    const { parser } = stream();
    parser.feed({
      type: 'system',
      subtype: 'compact_boundary',
      compact_metadata: { pre_tokens: 27200, post_tokens: 2000 },
    });
    expect(parser.compacted).toEqual({ before: 27200, after: 2000 });
  });

  it('writes the lines Claude Code reads', () => {
    expect(JSON.parse(userLine('hi'))).toMatchObject({
      type: 'user',
      message: { content: [{ type: 'text', text: 'hi' }] },
    });
    expect(JSON.parse(permissionResponse('r', true, { a: 1 }))).toEqual({
      type: 'control_response',
      response: {
        subtype: 'success',
        request_id: 'r',
        response: { behavior: 'allow', updatedInput: { a: 1 } },
      },
    });
    expect(JSON.parse(permissionResponse('r', false, {})).response.response.behavior).toBe('deny');
  });

  it('sizes usage and picks the window', () => {
    expect(usageSize({ input_tokens: 1, output_tokens: 2 })).toBe(3);
    expect(usageSize(null)).toBeNull();
    expect(windowOf({ a: { contextWindow: 5 }, b: { contextWindow: 9 } }, 'x')).toBe(9);
    expect(windowOf({}, 'x')).toBeNull();
  });
});

describe('the TrainLoss tools for Claude Code', () => {
  it('points Claude Code at the session and lets it read without asking', () => {
    const args = appToolArgs('http://127.0.0.1:5000/mcp', 'secret', ['list_models', 'read_paper']);
    expect(args[0]).toBe('--mcp-config');
    expect(JSON.parse(args[1]!)).toEqual({
      mcpServers: {
        trainloss: {
          type: 'http',
          url: 'http://127.0.0.1:5000/mcp',
          headers: { Authorization: 'Bearer secret' },
        },
      },
    });
    // Tools that change something are left to the permission prompt.
    expect(args.slice(2)).toEqual([
      '--allowedTools',
      'mcp__trainloss__list_models,mcp__trainloss__read_paper',
    ]);
  });
});
