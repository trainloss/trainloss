import { mkdir, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { app, net } from 'electron';
import { PAPERS, paperPdf, type Paper } from '@trainloss/models';
import { paperKey, type PaperRef } from '@shared/papers';
import { readPaperDetails } from './hub';

/**
 * Papers open in the PDF viewer from a copy kept in the app's data folder. The copy is
 * downloaded from the paper's open source (arXiv, the publisher's open archive or the
 * authors' own page) the first time it is opened; a model entry's paper may also be a PDF
 * the user gave the agent, kept when the entry was saved.
 */

export const MAX_PAPER_BYTES = 100 * 1024 * 1024;
const DOWNLOAD_TIMEOUT_MS = 90_000;

export type Fetcher = (url: string, signal: AbortSignal) => Promise<Response>;

/** A PDF starts with %PDF- within its first kilobyte. */
export function isPdf(bytes: Uint8Array): boolean {
  const head = Buffer.from(bytes.subarray(0, 1024)).toString('latin1');
  return head.includes('%PDF-');
}

function hostOf(url: string): string {
  try {
    return new URL(url).host;
  } catch {
    return url;
  }
}

async function readLimited(response: Response, limit: number): Promise<Uint8Array> {
  const reader = response.body?.getReader();
  if (!reader) return new Uint8Array(await response.arrayBuffer());
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > limit) {
      await reader.cancel();
      throw new Error(`The PDF is larger than ${limit / 1024 / 1024} MB`);
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

async function writeAtomically(file: string, bytes: Uint8Array): Promise<void> {
  await mkdir(dirname(file), { recursive: true });
  const partial = `${file}.${process.pid}.${Date.now()}.part`;
  await writeFile(partial, bytes);
  await rename(partial, file);
}

export class PaperStore {
  private readonly downloads = new Map<string, Promise<Uint8Array>>();

  constructor(
    private readonly folder: string,
    private readonly fetcher: Fetcher,
    /** A model entry's paper, by the entry and the paper's id. */
    private readonly customPaper: (model: string, id: string) => Promise<Paper | null>,
    /** What is known of a paper on arXiv, by its number. */
    private readonly arxivPaper: (id: string) => Promise<Paper>,
  ) {}

  /** Where a paper's copy is kept. */
  file(ref: PaperRef): string {
    switch (ref.kind) {
      case 'builtin':
        return join(this.folder, `${ref.id}.pdf`);
      case 'custom':
        return join(this.folder, 'custom', ref.model, `${ref.id}.pdf`);
      case 'arxiv':
        return join(this.folder, 'arxiv', `${ref.id}.pdf`);
    }
  }

  async paper(ref: PaperRef): Promise<Paper> {
    const found = await this.find(ref);
    if (!found) throw new Error(`There is no paper ${paperKey(ref)}`);
    return found;
  }

  private find(ref: PaperRef): Promise<Paper | null> | Paper | null {
    switch (ref.kind) {
      case 'builtin':
        return PAPERS.get(ref.id) ?? null;
      case 'custom':
        return this.customPaper(ref.model, ref.id);
      case 'arxiv':
        return this.arxivPaper(ref.id);
    }
  }

  /** True when the paper can be read: it has a copy here or an open one to download. */
  async readable(ref: PaperRef): Promise<boolean> {
    if (await this.cached(ref)) return true;
    return Boolean(paperPdf(await this.paper(ref)));
  }

  async cached(ref: PaperRef): Promise<boolean> {
    try {
      return (await stat(this.file(ref))).isFile();
    } catch {
      return false;
    }
  }

  /** The paper's PDF, downloaded the first time. */
  async read(ref: PaperRef): Promise<Uint8Array> {
    const file = this.file(ref);
    try {
      return new Uint8Array(await readFile(file));
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
    }
    const key = paperKey(ref);
    let pending = this.downloads.get(key);
    if (!pending) {
      pending = this.download(ref, file).finally(() => this.downloads.delete(key));
      this.downloads.set(key, pending);
    }
    return pending;
  }

  private async download(ref: PaperRef, file: string): Promise<Uint8Array> {
    const paper = await this.paper(ref);
    const url = paperPdf(paper);
    if (!url) {
      const where = paper.identifier ? ` ${paper.identifier} finds it in a library.` : '';
      throw new Error(`“${paper.title}” has no open copy to download.${where}`);
    }
    const host = hostOf(url);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), DOWNLOAD_TIMEOUT_MS);
    try {
      let response: Response;
      try {
        response = await this.fetcher(url, controller.signal);
      } catch (error) {
        const reason = controller.signal.aborted
          ? `no answer in ${DOWNLOAD_TIMEOUT_MS / 1000} seconds`
          : (error as Error).message;
        throw new Error(`Could not download “${paper.title}” from ${host}: ${reason}`, {
          cause: error,
        });
      }
      if (!response.ok) {
        throw new Error(`${host} answered ${response.status} when asked for “${paper.title}”`);
      }
      const declared = Number(response.headers.get('content-length') ?? 0);
      if (declared > MAX_PAPER_BYTES) {
        throw new Error(`“${paper.title}” is larger than ${MAX_PAPER_BYTES / 1024 / 1024} MB`);
      }
      const bytes = await readLimited(response, MAX_PAPER_BYTES);
      if (!isPdf(bytes)) {
        throw new Error(
          `${host} sent a web page instead of the PDF of “${paper.title}”. It may only serve the paper to a browser.`,
        );
      }
      await writeAtomically(file, bytes);
      return bytes;
    } finally {
      clearTimeout(timer);
    }
  }

  /** Keeps a PDF the user has as the copy of a model entry's paper. */
  async keep(ref: PaperRef, source: string): Promise<void> {
    const info = await stat(source);
    if (!info.isFile()) throw new Error(`Not a file: ${source}`);
    if (info.size > MAX_PAPER_BYTES) {
      throw new Error(`${source} is larger than ${MAX_PAPER_BYTES / 1024 / 1024} MB`);
    }
    const bytes = new Uint8Array(await readFile(source));
    if (!isPdf(bytes)) throw new Error(`${source} is not a PDF`);
    await writeAtomically(this.file(ref), bytes);
  }

  /** Drops the copies kept for a model entry's papers. */
  async forget(model: string): Promise<void> {
    await rm(join(this.folder, 'custom', model), { recursive: true, force: true });
  }
}

/** A paper as the Hub lists it. One it does not know still opens, by its number. */
async function describeArxivPaper(id: string): Promise<Paper> {
  const listed = await readPaperDetails(id).catch(() => null);
  const [first = '', ...others] = listed?.authors ?? [];
  return {
    id,
    title: listed?.title ?? `arXiv ${id}`,
    authors: others.length ? `${first} et al.` : first,
    // The first two digits of an arXiv number are the year it was submitted in.
    year: listed?.published
      ? new Date(listed.published).getFullYear()
      : 2000 + Number(id.slice(0, 2)),
    venue: 'arXiv',
    identifier: `arXiv:${id}`,
    contribution: listed?.summary ?? '',
  };
}

let store: PaperStore | null = null;
let lookup: (model: string, id: string) => Promise<Paper | null> = async () => null;

/** Sets where a model entry's papers are looked up, once the entry store exists. */
export function setCustomPaperLookup(next: (model: string, id: string) => Promise<Paper | null>) {
  lookup = next;
}

export function papers(): PaperStore {
  store ??= new PaperStore(
    join(app.getPath('userData'), 'papers'),
    (url, signal) => net.fetch(url, { signal, redirect: 'follow' }),
    (model, id) => lookup(model, id),
    describeArxivPaper,
  );
  return store;
}
