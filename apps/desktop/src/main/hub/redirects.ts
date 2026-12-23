/** One request without following it further: an answer, or the address it sends us on to. */
export type Hop = { response: Response } | { redirect: string };
export type SendOnce = (url: string, init: RequestInit) => Promise<Hop>;

/** The most a chain of redirects may have, as in browsers. */
const MAX_REDIRECTS = 20;

/**
 * Follows redirects the way browsers do: an address on another server is asked without the
 * Authorization header. The Hub sends every file request on to a storage server, and
 * Electron's own fetch would give that server the user's token.
 */
export async function followRedirects(
  send: SendOnce,
  url: string,
  init: RequestInit,
): Promise<Response> {
  const headers = new Headers(init.headers);
  let address = url;
  for (let count = 0; count <= MAX_REDIRECTS; count += 1) {
    const hop = await send(address, { ...init, headers });
    if ('response' in hop) return hop.response;
    const next = new URL(hop.redirect, address);
    if (next.origin !== new URL(address).origin) headers.delete('Authorization');
    address = next.href;
  }
  throw new Error(`${new URL(url).host} redirected more than ${MAX_REDIRECTS} times`);
}
