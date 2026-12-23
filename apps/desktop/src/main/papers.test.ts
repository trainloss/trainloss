import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it, vi } from 'vitest';
import type { Paper } from '@trainloss/models';

vi.mock('electron', () => ({ app: { getPath: () => tmpdir() }, net: { fetch: vi.fn() } }));

const { isPdf, MAX_PAPER_BYTES, PaperStore } = await import('./papers');

const folder = await mkdtemp(join(tmpdir(), 'trainloss-papers-'));
afterAll(() => rm(folder, { recursive: true, force: true }));

const PDF = new TextEncoder().encode('%PDF-1.5\n1 0 obj\n<<>>\nendobj\n%%EOF\n');
const PAGE = new TextEncoder().encode('<!doctype html><title>Sign in</title>');

const OWN: Paper = {
  id: 'smith-2026',
  title: 'A Small Model',
  authors: 'Smith',
  year: 2026,
  venue: 'arXiv',
  identifier: 'arXiv:2601.00001',
  contribution: 'A small model.',
};

function store(answer: (url: string) => Response | Promise<Response>, where = folder) {
  const asked: string[] = [];
  const papers = new PaperStore(
    where,
    async (url) => {
      asked.push(url);
      return answer(url);
    },
    async (model, id) => (model === 'small' && id === OWN.id ? OWN : null),
    async (id) => ({ ...OWN, id, title: `Paper ${id}`, identifier: `arXiv:${id}` }),
  );
  return { papers, asked };
}

describe('the paper store', () => {
  it('downloads a paper once, from its open copy, and reads the kept copy after', async () => {
    const { papers, asked } = store(() => new Response(PDF));
    const ref = { kind: 'builtin', id: 'vaswani-2017' } as const;
    const [first, second] = await Promise.all([papers.read(ref), papers.read(ref)]);
    expect(first).toEqual(PDF);
    expect(second).toEqual(PDF);
    expect(await papers.read(ref)).toEqual(PDF);
    expect(asked).toEqual(['https://arxiv.org/pdf/1706.03762']);
    expect(await papers.cached(ref)).toBe(true);
  });

  it('reads any paper on arXiv by its number, from a folder of its own', async () => {
    const where = await mkdtemp(join(folder, 'arxiv-'));
    const { papers, asked } = store(() => new Response(PDF), where);
    const ref = { kind: 'arxiv', id: '2305.07759' } as const;
    expect((await papers.paper(ref)).title).toBe('Paper 2305.07759');
    expect(await papers.read(ref)).toEqual(PDF);
    expect(asked).toEqual(['https://arxiv.org/pdf/2305.07759']);
    expect(papers.file(ref)).toBe(join(where, 'arxiv', '2305.07759.pdf'));
  });

  it('keeps nothing when the answer is a web page, an error or too large', async () => {
    const where = await mkdtemp(join(folder, 'bad-'));
    const ref = { kind: 'builtin', id: 'radford-2019' } as const;
    await expect(store(() => new Response(PAGE), where).papers.read(ref)).rejects.toThrow(
      /sent a web page instead of the PDF/,
    );
    await expect(
      store(() => new Response('gone', { status: 404 }), where).papers.read(ref),
    ).rejects.toThrow(/answered 404/);
    const huge = new Response(PDF, { headers: { 'content-length': String(MAX_PAPER_BYTES + 1) } });
    await expect(store(() => huge, where).papers.read(ref)).rejects.toThrow(/larger than 100 MB/);
    await expect(
      store(() => Promise.reject(new Error('offline')), where).papers.read(ref),
    ).rejects.toThrow(/Could not download .* offline/);
    expect(await store(() => new Response(PDF), where).papers.cached(ref)).toBe(false);
  });

  it('says where to find a paper that has no open copy', async () => {
    const { papers, asked } = store(() => new Response(PDF));
    const ref = { kind: 'builtin', id: 'hebb-1949' } as const;
    expect(await papers.readable(ref)).toBe(false);
    await expect(papers.read(ref)).rejects.toThrow(/has no open copy to download/);
    await expect(papers.read({ kind: 'builtin', id: 'nobody-1900' })).rejects.toThrow(
      'There is no paper nobody-1900',
    );
    expect(asked).toEqual([]);
  });

  it('keeps a PDF the user gave for a model entry, and forgets it with the entry', async () => {
    const { papers, asked } = store(() => new Response(PDF));
    const ref = { kind: 'custom', model: 'small', id: OWN.id } as const;
    const given = join(folder, 'given.pdf');
    await writeFile(given, PDF);
    await papers.keep(ref, given);
    expect(await papers.read(ref)).toEqual(PDF);
    expect(asked).toEqual([]);
    expect(papers.file(ref)).toBe(join(folder, 'custom', 'small', `${OWN.id}.pdf`));

    const page = join(folder, 'page.pdf');
    await writeFile(page, PAGE);
    await expect(papers.keep(ref, page)).rejects.toThrow('is not a PDF');
    expect(new Uint8Array(await readFile(papers.file(ref)))).toEqual(PDF);

    await papers.forget('small');
    await expect(stat(join(folder, 'custom', 'small'))).rejects.toThrow();
    // Without the kept copy, the entry's paper downloads from its arXiv number.
    expect(await papers.read(ref)).toEqual(PDF);
    expect(asked).toEqual(['https://arxiv.org/pdf/2601.00001']);
  });

  it('recognizes a PDF from its header', () => {
    expect(isPdf(PDF)).toBe(true);
    expect(isPdf(PAGE)).toBe(false);
  });
});
