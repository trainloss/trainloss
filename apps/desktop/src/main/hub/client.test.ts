import { describe, expect, it, vi } from 'vitest';
import { HubClient, HubError, hubFailure, nextCursor } from './client';

function client(
  answer: (url: string, init: RequestInit) => Response | Promise<Response>,
  options: { token?: string; endpoint?: string; now?: () => number } = {},
) {
  const asked: { url: string; token: string | null }[] = [];
  const hub = new HubClient({
    token: async () => options.token ?? null,
    endpoint: options.endpoint,
    ...(options.now ? { now: options.now } : {}),
    fetch: async (url, init) => {
      asked.push({ url, token: new Headers(init.headers).get('Authorization') });
      return answer(url, init);
    },
  });
  return { hub, asked };
}

const status =
  (code: number, headers: Record<string, string> = {}) =>
  () =>
    new Response('', { status: code, headers });

describe('HubClient', () => {
  it('sends the token to the Hub and its dataset server, and to nobody else', async () => {
    const { hub, asked } = client(() => new Response('{}'), { token: 'secret' });
    await hub.read('/api/models/a/b');
    await hub.read('https://datasets-server.huggingface.co/size?dataset=a');
    await hub.read('https://huggingface.co.example/api');
    await hub.read('https://cdn-lfs.hf.co/file');
    expect(asked.map(({ token }) => token)).toEqual(['Bearer secret', 'Bearer secret', null, null]);
  });

  it('uses the Hub that HF_ENDPOINT names, with the dataset server beside it', () => {
    const { hub } = client(() => new Response(''), { endpoint: 'https://hub.example/' });
    expect(hub.endpoint).toBe('https://hub.example');
    expect(hub.rowsEndpoint).toBe('https://datasets-server.hub.example');
    expect(client(() => new Response(''), { endpoint: ' ' }).hub.host).toBe('huggingface.co');
    // A test server has one address for both.
    const local = client(() => new Response(''), { endpoint: 'http://127.0.0.1:80' }).hub;
    expect(local.rowsEndpoint).toBe('http://127.0.0.1:80');
  });

  it('asks once for the same answer, and again when it is old or the token changed', async () => {
    let time = 0;
    const { hub, asked } = client(() => new Response('{"id":1}'), { now: () => time });
    await Promise.all([hub.json('/api/x'), hub.json('/api/x')]);
    expect(await hub.json('/api/x')).toEqual({ id: 1 });
    expect(asked).toHaveLength(1);
    time = 6 * 60_000;
    await hub.json('/api/x');
    expect(asked).toHaveLength(2);
    hub.forget();
    await hub.json('/api/x');
    expect(asked).toHaveLength(3);
  });

  it('does not keep a failed answer', async () => {
    let working = false;
    const { hub } = client(() => (working ? new Response('ok') : status(503)()));
    await expect(hub.read('/api/x')).rejects.toThrow(/not working right now/);
    working = true;
    expect((await hub.read('/api/x')).text).toBe('ok');
  });

  it('gives up on an answer that does not start', async () => {
    vi.useFakeTimers();
    try {
      const { hub } = client(
        (_url, init) =>
          new Promise((_resolve, reject) => {
            init.signal?.addEventListener('abort', () => reject(new Error('aborted')));
          }),
      );
      const asking = expect(hub.read('/api/x')).rejects.toThrow(
        'huggingface.co did not answer in 30 seconds',
      );
      await vi.advanceTimersByTimeAsync(31_000);
      await asking;
    } finally {
      vi.useRealTimers();
    }
  });

  it('passes on a cancelled request as cancelled, not as a lost connection', async () => {
    const stop = new AbortController();
    const { hub } = client(async (_url, init) => {
      stop.abort(new Error('stopped'));
      init.signal?.throwIfAborted();
      return new Response('');
    });
    await expect(hub.open('/api/x', { signal: stop.signal })).rejects.toThrow('stopped');
  });
});

describe('hubFailure', () => {
  const failure = async (answer: () => Response, token?: string) => {
    const { hub } = client(answer, token ? { token } : {});
    return hub.read('/api/x').then(
      () => null,
      (error: unknown) => hubFailure(error).kind,
    );
  };

  it('tells apart what the user can do about it', async () => {
    expect(await failure(status(401, { 'X-Error-Code': 'GatedRepo' }))).toBe('locked');
    expect(await failure(status(401))).toBe('locked');
    expect(await failure(status(404, { 'X-Error-Code': 'RepoNotFound' }))).toBe('missing');
    expect(await failure(status(429))).toBe('busy');
    expect(await failure(status(502))).toBe('busy');
    expect(
      await failure(() => {
        throw new TypeError('net::ERR_INTERNET_DISCONNECTED');
      }),
    ).toBe('offline');
    expect(hubFailure(new Error('Not a search'))).toEqual({
      kind: 'other',
      message: 'Not a search',
    });
    expect(new HubError('x', null).unreachable).toBe(true);
  });
});

describe('nextCursor', () => {
  it('reads where the next page starts, and null on the last one', () => {
    expect(
      nextCursor('<https://huggingface.co/api/models?limit=30&cursor=eyJ4%3D%3D>; rel="next"'),
    ).toBe('eyJ4==');
    expect(nextCursor(null)).toBeNull();
    expect(nextCursor('<https://huggingface.co/api/models>; rel="prev"')).toBeNull();
  });
});
