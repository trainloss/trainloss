import { readdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { marked } from 'marked';

/** The repository root. The site renders its docs folder and some of its top-level files. */
const ROOT = join(process.cwd(), '..', '..');
const DOCS = join(ROOT, 'docs');

/** Sections of the docs, in order. Documents not listed here go under the last one. */
export const DOC_GROUPS: { title: string; slugs: string[] }[] = [
  { title: 'Get started', slugs: ['getting-started'] },
  { title: 'Guides', slugs: ['run-targets', 'memory'] },
  { title: 'Develop', slugs: ['extending'] },
];

export interface Heading {
  id: string;
  text: string;
}

export interface Doc {
  slug: string;
  title: string;
  /** The first paragraph, as plain text. */
  summary: string;
  /** The second-level headings, for the page outline. */
  headings: Heading[];
  html: string;
}

function plain(markdown: string): string {
  return markdown
    .replace(/`([^`]*)`/g, '$1')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/[*_]/g, '')
    .trim();
}

/** The anchor GitHub gives a heading, so links written for the repository work here too. */
function slugify(text: string): string {
  return text
    .toLowerCase()
    .replace(/<[^>]*>/g, '')
    .replace(/&[a-z]+;|&#\d+;/g, '')
    .replace(/[^\w\- ]/g, '')
    .trim()
    .replace(/ /g, '-');
}

function decode(html: string): string {
  return html
    .replace(/<[^>]*>/g, '')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'");
}

/** Gives every second- and third-level heading an id, and lists the second-level ones. */
function anchorHeadings(html: string): { html: string; headings: Heading[] } {
  const headings: Heading[] = [];
  const used = new Set<string>();
  const out = html.replace(
    /<h([23])>([\s\S]*?)<\/h\1>/g,
    (_match, level: string, inner: string) => {
      const base = slugify(inner) || 'section';
      let id = base;
      for (let n = 1; used.has(id); n++) id = `${base}-${n}`;
      used.add(id);
      if (level === '2') headings.push({ id, text: decode(inner) });
      return `<h${level} id="${id}">${inner}</h${level}>`;
    },
  );
  return { html: out, headings };
}

/** Links between documents point at their pages on the site. */
function siteLinks(html: string): string {
  return html.replace(/href="([\w-]+)\.md(#[\w-]+)?"/g, 'href="/docs/$1/$2"');
}

/** Renders a Markdown file whose first line is its title. */
async function render(path: string, slug: string): Promise<Doc> {
  const markdown = await readFile(path, 'utf8');
  const [first = '', ...rest] = markdown.split('\n');
  const title = first.replace(/^#\s+/, '').trim();
  const body = rest.join('\n').trim();
  const summary = plain(body.split(/\n\s*\n/)[0] ?? '');
  const { html, headings } = anchorHeadings(siteLinks(await marked.parse(body, { gfm: true })));
  return { slug, title, summary, headings, html };
}

export async function docSlugs(): Promise<string[]> {
  const files = (await readdir(DOCS)).filter((name) => name.endsWith('.md'));
  const order = DOC_GROUPS.flatMap((group) => group.slugs);
  const rank = (slug: string) => {
    const index = order.indexOf(slug);
    return index === -1 ? order.length : index;
  };
  return files
    .map((name) => name.slice(0, -3))
    .sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}

export async function allDocs(): Promise<Doc[]> {
  return Promise.all((await docSlugs()).map(getDoc));
}

export function getDoc(slug: string): Promise<Doc> {
  return render(join(DOCS, `${slug}.md`), slug);
}

/** The docs in their sections, for the sidebar and the docs home. */
export async function groupedDocs(): Promise<{ title: string; docs: Doc[] }[]> {
  const docs = await allDocs();
  const placed = new Set(DOC_GROUPS.flatMap((group) => group.slugs));
  const groups = DOC_GROUPS.map((group) => ({
    title: group.title,
    docs: group.slugs
      .map((slug) => docs.find((doc) => doc.slug === slug))
      .filter((doc): doc is Doc => Boolean(doc)),
  }));
  const rest = docs.filter((doc) => !placed.has(doc.slug));
  groups[groups.length - 1]?.docs.push(...rest);
  return groups.filter((group) => group.docs.length > 0);
}

/** The repository's security policy, shown on the Security page. */
export function getSecurityPolicy(): Promise<Doc> {
  return render(join(ROOT, 'SECURITY.md'), 'security');
}
