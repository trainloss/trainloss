import { describe, expect, it } from 'vitest';
import { followRedirects, type Hop } from './redirects';

/** Answers each address from a map and records what it was asked with. */
function server(hops: Record<string, Hop>) {
  const asked: { url: string; token: string | null; range: string | null }[] = [];
  return {
    asked,
    send: async (url: string, init: RequestInit): Promise<Hop> => {
      const headers = new Headers(init.headers);
      asked.push({ url, token: headers.get('Authorization'), range: headers.get('Range') });
      const hop = hops[url];
      if (!hop) throw new Error(`Nothing at ${url}`);
      return hop;
    },
  };
}

const init = { headers: { Authorization: 'Bearer secret', Range: 'bytes=0-7' } };

describe('followRedirects', () => {
  it('keeps the token on the same server and drops it on another', async () => {
    const { asked, send } = server({
      'https://huggingface.co/gpt2/resolve/main/model.safetensors': {
        redirect: '/openai-community/gpt2/resolve/main/model.safetensors',
      },
      'https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors': {
        redirect: 'https://storage.example/blob?signature=1',
      },
      'https://storage.example/blob?signature=1': { response: new Response('weights') },
    });
    const response = await followRedirects(
      send,
      'https://huggingface.co/gpt2/resolve/main/model.safetensors',
      init,
    );
    expect(await response.text()).toBe('weights');
    expect(asked.map(({ token }) => token)).toEqual(['Bearer secret', 'Bearer secret', null]);
    // Everything else about the request goes along.
    expect(asked.map(({ range }) => range)).toEqual(['bytes=0-7', 'bytes=0-7', 'bytes=0-7']);
  });

  it('does not send the token again to a server it came back to', async () => {
    const { asked, send } = server({
      'https://a.example/1': { redirect: 'https://b.example/2' },
      'https://b.example/2': { redirect: 'https://a.example/3' },
      'https://a.example/3': { response: new Response('done') },
    });
    await followRedirects(send, 'https://a.example/1', init);
    expect(asked.map(({ token }) => token)).toEqual(['Bearer secret', null, null]);
  });

  it('gives up on a redirect that never ends', async () => {
    const { send } = server({ 'https://a.example/': { redirect: '/' } });
    await expect(followRedirects(send, 'https://a.example/', init)).rejects.toThrow(
      'a.example redirected more than 20 times',
    );
  });
});
