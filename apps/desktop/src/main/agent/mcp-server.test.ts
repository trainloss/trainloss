import { request } from 'node:http';
import { afterAll, describe, expect, it } from 'vitest';
import { ToolServer, type SessionOptions, type ToolSession } from './mcp-server';
import { toolSchema } from './input';
import type { Tool } from './types';

const ran: string[] = [];

const TOOLS: Tool[] = [
  {
    name: 'list_things',
    description: 'Lists things.',
    schema: toolSchema({}, []),
    needsApproval: false,
    subject: '',
    run: async () => {
      ran.push('list_things');
      return 'one, two';
    },
  },
  {
    name: 'change_thing',
    description: 'Changes a thing.',
    schema: toolSchema({ name: { type: 'string', description: 'Which thing.' } }, ['name']),
    needsApproval: true,
    subject: 'name',
    run: async (input) => {
      ran.push(`change_thing ${String(input['name'])}`);
      return `Changed ${String(input['name'])}`;
    },
  },
  {
    name: 'fail',
    description: 'Always fails.',
    schema: toolSchema({}, []),
    needsApproval: false,
    subject: '',
    run: async () => {
      throw new Error('It broke');
    },
  },
];

const server = new ToolServer(() => TOOLS, {
  name: 'trainloss',
  title: 'TrainLoss',
  version: '0.1.0',
  instructions: 'Use the tools.',
});
afterAll(() => server.close());

function open(approve: SessionOptions['approve'] = null): Promise<ToolSession> {
  return server.open({ approve, signal: new AbortController().signal });
}

async function rpc(session: ToolSession, body: unknown, headers: Record<string, string> = {}) {
  const response = await fetch(session.url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json, text/event-stream',
      Authorization: `Bearer ${session.token}`,
      ...headers,
    },
    body: JSON.stringify(body),
  });
  const text = await response.text();
  const json = response.headers.get('content-type')?.startsWith('application/json');
  return { status: response.status, body: json && text ? JSON.parse(text) : text };
}

/** The status of a POST sent with this Host header. */
function statusFor(session: ToolSession, body: unknown, host: string): Promise<number> {
  return new Promise((done, fail) => {
    const sent = request(
      session.url,
      {
        method: 'POST',
        headers: {
          Host: host,
          'Content-Type': 'application/json',
          Authorization: `Bearer ${session.token}`,
        },
      },
      (response) => {
        response.resume();
        response.on('end', () => done(response.statusCode ?? 0));
      },
    );
    sent.on('error', fail);
    sent.end(JSON.stringify(body));
  });
}

describe('the MCP server for the app tools', () => {
  it('answers the handshake on 127.0.0.1 with the protocol version the client asked for', async () => {
    const session = await open();
    expect(session.url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/mcp$/);
    const { status, body } = await rpc(session, {
      jsonrpc: '2.0',
      id: 1,
      method: 'initialize',
      params: { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'test' } },
    });
    expect(status).toBe(200);
    expect(body.result).toMatchObject({
      protocolVersion: '2025-06-18',
      capabilities: { tools: { listChanged: false } },
      serverInfo: { name: 'trainloss', version: '0.1.0' },
      instructions: 'Use the tools.',
    });
    // The client's notification after the handshake needs no answer.
    const notified = await rpc(session, { jsonrpc: '2.0', method: 'notifications/initialized' });
    expect(notified.status).toBe(202);
    session.close();
  });

  it('lists each tool with its schema and whether it only reads', async () => {
    const session = await open();
    const { body } = await rpc(session, { jsonrpc: '2.0', id: 2, method: 'tools/list' });
    expect(body.result.tools.map((tool: { name: string }) => tool.name)).toEqual([
      'list_things',
      'change_thing',
      'fail',
    ]);
    expect(body.result.tools[1]).toMatchObject({
      inputSchema: { type: 'object', required: ['name'] },
      annotations: { readOnlyHint: false, destructiveHint: true },
    });
    session.close();
  });

  it('runs a tool, and reports its failures and bad input as tool errors', async () => {
    const session = await open();
    const call = (name: string, args: unknown, id: number) =>
      rpc(session, { jsonrpc: '2.0', id, method: 'tools/call', params: { name, arguments: args } });
    expect((await call('list_things', {}, 3)).body.result).toEqual({
      content: [{ type: 'text', text: 'one, two' }],
      isError: false,
    });
    expect((await call('fail', {}, 4)).body.result).toEqual({
      content: [{ type: 'text', text: 'It broke' }],
      isError: true,
    });
    expect((await call('change_thing', { name: 3 }, 5)).body.result.content[0].text).toBe(
      'Invalid input: name must be a string',
    );
    expect((await call('nothing', {}, 6)).body.result.isError).toBe(true);
    const unknown = await rpc(session, { jsonrpc: '2.0', id: 7, method: 'resources/list' });
    expect(unknown.body.error.code).toBe(-32601);
    session.close();
  });

  it('asks before a tool that changes something when the session asks, and runs it only if allowed', async () => {
    const asked: string[] = [];
    let allow = false;
    const session = await open(async (tool, input) => {
      asked.push(`${tool.name} ${String(input['name'])}`);
      return allow;
    });
    const call = (id: number) =>
      rpc(session, {
        jsonrpc: '2.0',
        id,
        method: 'tools/call',
        params: { name: 'change_thing', arguments: { name: 'gpt2' } },
      });
    ran.length = 0;
    expect((await call(8)).body.result).toEqual({
      content: [{ type: 'text', text: 'The user denied this call.' }],
      isError: true,
    });
    expect(ran).toEqual([]);
    allow = true;
    expect((await call(9)).body.result.content[0].text).toBe('Changed gpt2');
    expect(ran).toEqual(['change_thing gpt2']);
    expect(asked).toEqual(['change_thing gpt2', 'change_thing gpt2']);
    session.close();
  });

  it('refuses web pages, other host names, wrong tokens and ended sessions', async () => {
    const session = await open();
    const ping = { jsonrpc: '2.0', id: 10, method: 'ping' };
    expect((await rpc(session, ping)).status).toBe(200);
    expect((await rpc(session, ping, { Origin: 'https://example.com' })).status).toBe(403);
    expect((await rpc(session, ping, { Authorization: 'Bearer nope' })).status).toBe(403);
    // fetch drops a Host header it is given, so this one goes through node:http.
    const port = new URL(session.url).port;
    expect(await statusFor(session, ping, `evil.test:${port}`)).toBe(403);
    expect(await statusFor(session, ping, `localhost:${port}`)).toBe(200);
    const stream = await fetch(session.url, {
      headers: { Authorization: `Bearer ${session.token}` },
    });
    expect(stream.status).toBe(405);
    session.close();
    expect((await rpc(session, ping)).status).toBe(403);
  });
});
