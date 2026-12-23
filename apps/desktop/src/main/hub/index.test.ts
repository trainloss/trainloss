import { tmpdir } from 'node:os';
import { describe, expect, it, vi } from 'vitest';
import { hubQuery } from '@shared/hub';
import { bytes, fakeHub, listed, ROWS } from './fake-hub';

vi.mock('electron', () => ({ app: { getPath: () => tmpdir() }, net: {}, safeStorage: {} }));

const { readCard, readDatasetDetails, readModelDetails, readPaperDetails, readPicture, searchHub } =
  await import('./index');

const answers =
  (status: number, headers: Record<string, string> = {}) =>
  () =>
    new Response('{}', { status, headers });

describe('searchHub', () => {
  it('finds a paper by its number without a search, which the Hub allows few of', async () => {
    const paper = { id: '2305.07759', title: 'TinyStories', authors: [{ name: 'Ronen Eldan' }] };
    const { client, asked } = fakeHub({ '/api/papers/2305.07759': paper });
    const found = await searchHub(hubQuery('papers', { text: 'arXiv:2305.07759v2' }), null, client);
    expect(found).toMatchObject({
      items: [{ id: '2305.07759', title: 'TinyStories' }],
      next: null,
    });
    expect(asked).toHaveLength(1);
  });

  it('keeps a paper the Hub has no page for, since arXiv has it', async () => {
    const { client } = fakeHub({});
    const query = hubQuery('papers', { text: '2401.00001' });
    expect((await searchHub(query, null, client)).items).toMatchObject([
      { id: '2401.00001', title: 'arXiv 2401.00001', authors: [] },
    ]);
    await expect(readPaperDetails('2401.00001', client)).rejects.toThrow('Its PDF is on arXiv');
  });
});

describe('readModelDetails', () => {
  const files = [
    listed('config.json', bytes('{}')),
    listed('model.safetensors', new Uint8Array(4000), true),
    listed('tokenizer.json', bytes('{}')),
    listed('pytorch_model.bin', new Uint8Array(4100), true),
  ];
  const model = { id: 'owner/name', sha: 'abc', siblings: files, tags: ['llama'], gated: false };
  const CONFIG = '/owner/name/resolve/abc/config.json';

  it('puts together what the listing, the files and the configuration say', async () => {
    const { client } = fakeHub({
      '/api/models/owner/name': model,
      [CONFIG]: { model_type: 'llama' },
    });
    const details = await readModelDetails('owner/name', client);
    expect(details).toMatchObject({
      type: 'llama',
      weights: 'safetensors',
      bytes: 4000,
      revision: 'abc',
      locked: null,
      config: { model_type: 'llama' },
      // The PyTorch copy of the same weights is left out.
      download: { files: 3, bytes: 4004 },
    });
  });

  it('says why the files of a gated model cannot be read, and shows the rest', async () => {
    const gated = { ...model, gated: 'manual' };
    const answer = answers(401, { 'X-Error-Code': 'GatedRepo' });
    const without = fakeHub({ '/api/models/owner/name': gated, [CONFIG]: answer });
    const details = await readModelDetails('owner/name', without.client);
    expect(details.locked).toContain('which you can add in Settings');
    expect(details.files).toHaveLength(4);
    const refused = fakeHub({ '/api/models/owner/name': gated, [CONFIG]: answer }, 'hf_x');
    expect((await readModelDetails('owner/name', refused.client)).locked).toContain(
      'has no access to it',
    );
  });

  it('takes only names a repository can have', async () => {
    const { client, asked } = fakeHub({});
    await expect(readModelDetails('../api/whoami', client)).rejects.toThrow('Not a Hugging Face');
    expect(asked).toEqual([]);
  });
});

describe('readDatasetDetails', () => {
  const dataset = { id: 'owner/data', sha: 'abc', tags: [], description: 'Rows.' };

  it('describes a dataset whose rows need access, or cannot be shown', async () => {
    const size = `${ROWS}/size?dataset=owner%2Fdata`;
    const { client, answer } = fakeHub({
      '/api/datasets/owner/data': dataset,
      [size]: answers(401),
    });
    expect(await readDatasetDetails('owner/data', client)).toMatchObject({
      description: 'Rows.',
      subsets: [],
      locked: expect.stringContaining('which you can add in Settings') as string,
      problem: null,
    });
    answer(size, answers(500));
    expect(await readDatasetDetails('owner/data', client)).toMatchObject({
      locked: null,
      problem: 'The Hugging Face Hub cannot show the rows of this dataset',
    });
  });
});

describe('readCard', () => {
  it('leaves out the metadata, and is null without a card', async () => {
    const card = '---\r\nlicense: mit\r\n---\r\n# Name\r\n\r\n---\r\n\r\nText';
    const { client } = fakeHub({ '/datasets/owner/data/resolve/abc/README.md': card });
    expect(await readCard('dataset', 'owner/data', 'abc', client)).toBe(
      '# Name\r\n\r\n---\r\n\r\nText',
    );
    expect(await readCard('model', 'owner/data', 'abc', client)).toBeNull();
    await expect(readCard('model', 'owner/data', '../main', client)).rejects.toThrow();
  });
});

describe('readPicture', () => {
  const picture = () => new Response(bytes('png'), { headers: { 'Content-Type': 'image/png' } });

  it('asks only Hugging Face’s own servers, and takes only pictures', async () => {
    const { client, asked } = fakeHub({
      '/owner/name/resolve/main/plot.png': picture,
      'https://cdn-uploads.huggingface.co/x.png': picture,
      '/owner/name/resolve/main/page': () =>
        new Response('<html>', { headers: { 'Content-Type': 'text/html' } }),
    });
    expect(await readPicture('/owner/name/resolve/main/plot.png', client)).toHaveLength(3);
    expect(await readPicture('https://cdn-uploads.huggingface.co/x.png', client)).toHaveLength(3);
    await expect(readPicture('/owner/name/resolve/main/page', client)).rejects.toThrow(
      'Not a picture',
    );
    const before = asked.length;
    for (const address of [
      'https://example.com/x.png',
      'https://huggingface.co.example.com/x.png',
      'http://huggingface.co/x.png',
      '//example.com/x.png',
      'file:///etc/passwd',
    ]) {
      await expect(readPicture(address, client), address).rejects.toThrow('Not a picture on');
    }
    expect(asked).toHaveLength(before);
  });
});
