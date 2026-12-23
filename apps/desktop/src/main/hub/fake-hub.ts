import { createHash } from 'node:crypto';
import { HubClient } from './client';

/** A stand-in for the Hub in tests: answers from a map of addresses and records each request. */
export interface FakeHub {
  client: HubClient;
  asked: { url: string; method: string; range: string | null; token: string | null }[];
  /** Changes what an address answers from now on. */
  answer(address: string, answer: Answer): void;
}

export type Answer = unknown | ((request: { range: number }) => Response | Promise<Response>);

export const HUB = 'https://hub.test';
export const ROWS = 'https://datasets-server.hub.test';

/** Answers a file the way the Hub's storage does, from a given byte on. */
export function serveFile(content: Uint8Array): (request: { range: number }) => Response {
  return ({ range }: { range: number }) =>
    new Response(content.slice(range), { status: range ? 206 : 200 });
}

export function fakeHub(answers: Record<string, Answer>, token: string | null = null): FakeHub {
  const known = new Map(Object.entries(answers));
  const asked: FakeHub['asked'] = [];
  const client = new HubClient({
    endpoint: HUB,
    token: async () => token,
    fetch: async (url, init) => {
      const headers = new Headers(init.headers);
      const range = headers.get('Range');
      asked.push({
        url,
        method: init.method ?? 'GET',
        range,
        token: headers.get('Authorization'),
      });
      init.signal?.throwIfAborted();
      const path = url.replace(HUB, '');
      const answer = known.get(path) ?? known.get(path.split('?')[0]!);
      if (answer === undefined) {
        return new Response('{"error":"Repository not found"}', { status: 404 });
      }
      if (typeof answer === 'function') {
        return (answer as (request: { range: number }) => Response)({
          range: Number(/^bytes=(\d+)-/.exec(range ?? '')?.[1] ?? 0),
        });
      }
      return new Response(typeof answer === 'string' ? answer : JSON.stringify(answer));
    },
  });
  return { client, asked, answer: (address, answer) => known.set(address, answer) };
}

export const sha256 = (content: Uint8Array) => createHash('sha256').update(content).digest('hex');

export const gitHash = (content: Uint8Array) =>
  createHash('sha1').update(`blob ${content.byteLength}\0`).update(content).digest('hex');

/** The list entry of a repository's file, as `?blobs=true` gives it. */
export function listed(name: string, content: Uint8Array, large = false) {
  return {
    rfilename: name,
    size: content.byteLength,
    blobId: gitHash(content),
    ...(large ? { lfs: { sha256: sha256(content), size: content.byteLength } } : {}),
  };
}

export const bytes = (text: string) => new TextEncoder().encode(text);
