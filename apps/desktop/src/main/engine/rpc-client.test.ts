import { describe, expect, it, vi } from 'vitest';
import { failedCall, RpcClient, RpcError } from './rpc-client';

function setup() {
  const written: string[] = [];
  const notifications: [string, unknown][] = [];
  const client = new RpcClient(
    (line) => written.push(line),
    (method, params) => notifications.push([method, params]),
  );
  return { client, written, notifications };
}

describe('RpcClient', () => {
  it('writes requests and resolves responses split across chunks', async () => {
    const { client, written } = setup();
    const result = client.call<number>('test.add', { a: 1, b: 2 });
    expect(JSON.parse(written[0]!)).toMatchObject({ id: 1, method: 'test.add' });
    client.receive('{"jsonrpc":"2.0","id":1,');
    client.receive('"result":3}\n');
    await expect(result).resolves.toBe(3);
  });

  it('rejects with the server error code', async () => {
    const { client } = setup();
    const result = client.call('nope');
    client.receive('{"jsonrpc":"2.0","id":1,"error":{"code":-32601,"message":"Unknown"}}\n');
    await expect(result).rejects.toMatchObject({ code: -32601, message: 'Unknown' });
  });

  it('passes notifications through', () => {
    const { client, notifications } = setup();
    client.receive('{"jsonrpc":"2.0","method":"progress","params":{"done":1}}\n');
    expect(notifications).toEqual([['progress', { done: 1 }]]);
  });

  it('times out slow calls', async () => {
    vi.useFakeTimers();
    const { client } = setup();
    const result = client.call('slow', {}, 1000);
    vi.advanceTimersByTime(1001);
    await expect(result).rejects.toBeInstanceOf(RpcError);
    vi.useRealTimers();
  });

  it('fails pending calls when the server goes away', async () => {
    const { client } = setup();
    const result = client.call('anything');
    client.failAll('Engine stopped');
    await expect(result).rejects.toThrow('Engine stopped');
    expect(client.busy).toBe(false);
  });
});

describe('failedCall', () => {
  it('passes on packages the app may install', () => {
    const error = new RpcError('The Inference view needs the torch package', -32001, {
      packages: ['torch', 'transformers'],
    });
    expect(failedCall(error)).toEqual({
      ok: false,
      code: -32001,
      message: 'The Inference view needs the torch package',
      missingPackages: ['torch', 'transformers'],
    });
  });

  it('offers no install when any package is not on the list', () => {
    const error = new RpcError('Needs packages', -32001, { packages: ['torch', 'evil-package'] });
    expect(failedCall(error)).not.toHaveProperty('missingPackages');
    expect(failedCall(new RpcError('Needs packages', -32001, { packages: [] }))).not.toHaveProperty(
      'missingPackages',
    );
  });

  it('reports other errors without a code from the engine', () => {
    expect(failedCall(new Error('spawn failed'))).toEqual({
      ok: false,
      code: -32000,
      message: 'spawn failed',
    });
  });
});
