import { readdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { marked } from 'marked';

/** The repository's docs folder, which the site renders as its documentation. */
const DOCS = join(process.cwd(), '..', '..', 'docs');

/** Order of documents in the index; others follow alphabetically. */
const ORDER = ['getting-started', 'run-targets', 'extending', 'memory'];

export interface Doc {
  slug: string;
  title: string;
  /** The first paragraph, as plain text. */
  summary: string;
  html: string;
}

function plain(markdown: string): string {
  return markdown
    .replace(/`([^`]*)`/g, '$1')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/[*_]/g, '')
    .trim();
}

/** Links between documents point at their pages on the site. */
function siteLinks(html: string): string {
  return html.replace(/href="([\w-]+)\.md(#[\w-]+)?"/g, 'href="/docs/$1/$2"');
}

async function readDoc(slug: string): Promise<Doc> {
  const markdown = await readFile(join(DOCS, `${slug}.md`), 'utf8');
  const [first = '', ...rest] = markdown.split('\n');
  const title = first.replace(/^#\s+/, '').trim();
  const body = rest.join('\n').trim();
  const summary = plain(body.split(/\n\s*\n/)[0] ?? '');
  const html = siteLinks(await marked.parse(body, { gfm: true }));
  return { slug, title, summary, html };
}

export async function docSlugs(): Promise<string[]> {
  const files = (await readdir(DOCS)).filter((name) => name.endsWith('.md'));
  const slugs = files.map((name) => name.slice(0, -3));
  const rank = (slug: string) => {
    const index = ORDER.indexOf(slug);
    return index === -1 ? ORDER.length : index;
  };
  return slugs.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}

export async function allDocs(): Promise<Doc[]> {
  return Promise.all((await docSlugs()).map(readDoc));
}

export function getDoc(slug: string): Promise<Doc> {
  return readDoc(slug);
}
