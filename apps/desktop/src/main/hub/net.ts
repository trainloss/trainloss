import { Readable } from 'node:stream';
import type { ReadableStream } from 'node:stream/web';
import { net, type IncomingMessage } from 'electron';
import type { Fetcher } from './client';
import { followRedirects, type Hop } from './redirects';

const NO_BODY = new Set([204, 205, 304]);

function toResponse(message: IncomingMessage): Response {
  const headers = new Headers();
  for (const [name, value] of Object.entries(message.headers)) {
    headers.set(name, Array.isArray(value) ? value.join(', ') : String(value));
  }
  const body = NO_BODY.has(message.statusCode)
    ? null
    : (Readable.toWeb(message as unknown as Readable) as ReadableStream<Uint8Array>);
  return new Response(body, {
    status: message.statusCode,
    statusText: message.statusMessage,
    headers,
  });
}

/**
 * One request over Chromium's network, which follows the system's proxy settings. Nothing
 * is kept in the browser cache, where a model's weights would push out everything else, and
 * no cookies are sent or stored.
 */
function sendOnce(url: string, init: RequestInit): Promise<Hop> {
  return new Promise((resolve, reject) => {
    const { signal } = init;
    if (signal?.aborted) {
      reject(signal.reason as Error);
      return;
    }
    const request = net.request({
      url,
      method: init.method ?? 'GET',
      redirect: 'manual',
      credentials: 'omit',
      cache: 'no-store',
    });
    new Headers(init.headers).forEach((value, name) => request.setHeader(name, value));
    signal?.addEventListener(
      'abort',
      () => {
        request.abort();
        reject(signal.reason as Error);
      },
      { once: true },
    );
    // Not followed here, which ends this request.
    request.on('redirect', (_status, _method, address) => resolve({ redirect: address }));
    request.on('response', (message) => resolve({ response: toResponse(message) }));
    request.on('error', reject);
    request.end(typeof init.body === 'string' ? init.body : undefined);
  });
}

export const fetchFromHub: Fetcher = (url, init) => followRedirects(sendOnce, url, init);
