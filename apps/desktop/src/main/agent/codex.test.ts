import { describe, expect, it, vi } from 'vitest';
import type { AgentItem } from '@shared/agent';
import { appToolConfig, CodexItems } from './codex';

vi.mock('../process', () => ({ killTree: vi.fn() }));

function items() {
  const shown = new Map<string, AgentItem>();
  const reader = new CodexItems({ put: (item) => shown.set(item.id, item) }, 'gpt');
  return { reader, shown: () => [...shown.values()] };
}

describe('Codex items', () => {
  it('streams a message and replaces it with the completed text', () => {
    const { reader, shown } = items();
    reader.item({ type: 'agentMessage', id: 'a', text: '' }, false);
    reader.delta('a', 'text', 'Hel');
    reader.delta('a', 'text', 'lo');
    expect(shown()).toMatchObject([{ kind: 'assistant', text: 'Hello' }]);
    reader.item({ type: 'agentMessage', id: 'a', text: 'Hello there' }, true);
    expect(shown()).toMatchObject([{ kind: 'assistant', text: 'Hello there' }]);
  });

  it('shows commands and file changes with their status', () => {
    const { reader, shown } = items();
    reader.item(
      { type: 'commandExecution', id: 'c', command: 'pytest', status: 'inProgress' },
      false,
    );
    reader.item(
      {
        type: 'commandExecution',
        id: 'c',
        command: 'pytest',
        status: 'completed',
        aggregatedOutput: '3 passed',
      },
      true,
    );
    reader.item(
      {
        type: 'fileChange',
        id: 'f',
        status: 'declined',
        changes: [{ path: 'a.py' }, { path: 'b.py' }],
      },
      true,
    );
    expect(shown()).toMatchObject([
      { kind: 'tool', name: 'Shell', subject: 'pytest', status: 'done', output: '3 passed' },
      { kind: 'tool', name: 'Edit', subject: 'a.py and 1 more', status: 'denied' },
    ]);
  });

  it('keeps an item waiting for approval until Codex moves it on', () => {
    const { reader, shown } = items();
    const waiting = reader.tool('c', 'Shell', 'rm x', { command: 'rm x' });
    reader.set('c', { ...waiting, status: 'approval' });
    reader.item(
      { type: 'commandExecution', id: 'c', command: 'rm x', status: 'inProgress' },
      false,
    );
    expect(shown()[0]).toMatchObject({ status: 'approval' });
  });

  it('measures the context from the last call and the reported window', () => {
    const { reader } = items();
    reader.usage({
      tokenUsage: {
        last: { totalTokens: 14100 },
        total: { totalTokens: 90000 },
        modelContextWindow: 272000,
      },
    });
    expect(reader.context()).toEqual({ tokens: 14100, window: 272000 });
  });
});

describe('the TrainLoss tools for Codex', () => {
  it('adds the session to the thread with TrainLoss asking before changes', () => {
    expect(
      appToolConfig({ url: 'http://127.0.0.1:5000/mcp', token: 'secret', close: () => {} }),
    ).toEqual({
      'mcp_servers.trainloss.url': 'http://127.0.0.1:5000/mcp',
      'mcp_servers.trainloss.http_headers': { Authorization: 'Bearer secret' },
      'mcp_servers.trainloss.default_tools_approval_mode': 'approve',
      'mcp_servers.trainloss.tool_timeout_sec': 180,
    });
  });
});
