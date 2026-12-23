import DOMPurify from 'dompurify';
import { marked } from 'marked';
import { takeFormulas, type Formula } from './math';
import type { JsonObject } from './nbformat';

/**
 * Output formats in the order a notebook shows them when an output offers several.
 * Images come before plain text so a figure shows instead of its description.
 */
export const MIME_ORDER = [
  'text/html',
  'image/png',
  'image/jpeg',
  'image/gif',
  'image/webp',
  'image/svg+xml',
  'text/markdown',
  'application/json',
  'text/latex',
  'text/plain',
];

export const IMAGE_TYPES = new Set(['image/png', 'image/jpeg', 'image/gif', 'image/webp']);

/** The first format in `MIME_ORDER` the bundle has, skipping ones listed in `skip`. */
export function pickMime(data: JsonObject, skip: ReadonlySet<string> = new Set()): string | null {
  for (const mime of MIME_ORDER) {
    if (skip.has(mime) || data[mime] === undefined) continue;
    if (mime === 'application/json' || typeof data[mime] === 'string') return mime;
  }
  return null;
}

// Outputs are shown inside the app's own page, so anything that could restyle the page,
// submit data or embed other documents is removed. Scripts never run: the page's content
// security policy blocks inline scripts as well.
const PURIFY = {
  FORBID_TAGS: [
    'style',
    'form',
    'input',
    'button',
    'textarea',
    'select',
    'iframe',
    'object',
    'embed',
    'link',
    'meta',
    'base',
  ],
  FORBID_ATTR: ['srcset', 'action', 'formaction'],
};

/** Stands in for a formula while Markdown is read, which passes these characters through. */
const mark = (index: number) => `\uE000${index}\uE001`;
const MARK = /\uE000(\d+)\uE001/;

/** Puts formulas back as elements that show their source until `RichHtml` sets them. */
function placeFormulas(body: HTMLElement, formulas: Formula[]): void {
  const page = body.ownerDocument;
  const element = ({ tex, display, source }: Formula) => {
    const span = page.createElement('span');
    span.setAttribute('data-math', tex);
    if (display) span.setAttribute('data-display', '');
    span.textContent = source;
    return span;
  };
  const texts: Text[] = [];
  const walker = page.createTreeWalker(body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) texts.push(walker.currentNode as Text);
  for (const text of texts) {
    // Every second part is the number of a formula.
    const parts = text.data.split(MARK);
    if (parts.length === 1) continue;
    text.replaceWith(
      ...parts.map((part, index) => {
        const formula = index % 2 ? formulas[Number(part)] : undefined;
        return formula ? element(formula) : part;
      }),
    );
  }
  for (const owner of body.querySelectorAll('[alt], [title]')) {
    for (const name of ['alt', 'title']) {
      const parts = owner.getAttribute(name)?.split(MARK);
      if (!parts || parts.length === 1) continue;
      const plain = parts.map((part, index) => (index % 2 ? formulas[Number(part)]?.source : part));
      owner.setAttribute(name, plain.join(''));
    }
  }
}

/**
 * The address on the Hugging Face Hub of a picture a card names, or null for a picture
 * from anywhere else.
 */
export type HubPictures = (source: string) => string | null;

/**
 * Leaves pictures in files for `RichHtml` to load. The page could not load them, and showed
 * a broken picture. Nothing is fetched from the web because a notebook names it, so a
 * picture there becomes a link. A card's own pictures come from the Hub, as the card does.
 */
function placePictures(body: HTMLElement, onHub?: HubPictures): void {
  for (const image of body.querySelectorAll('img')) {
    const source = image.getAttribute('src') ?? '';
    if (!source || /^(data|blob):/i.test(source)) continue;
    const address = onHub?.(source);
    if (address) {
      image.setAttribute('data-hub-src', address);
      image.removeAttribute('src');
      continue;
    }
    if (!/^(https?:)?\/\//i.test(source)) {
      image.setAttribute('data-src', source);
      image.removeAttribute('src');
      continue;
    }
    const name = image.alt || source.split(/[?#]/)[0]!.split('/').pop() || source;
    if (image.closest('a')) {
      image.replaceWith(name);
      continue;
    }
    const link = body.ownerDocument.createElement('a');
    link.setAttribute('href', source.replace(/^\/\//, 'https://'));
    link.textContent = `Picture: ${name}`;
    image.replaceWith(link);
  }
}

/** HTML that is safe to show in the page, for `RichHtml`. */
export function sanitizeHtml(html: string, formulas: Formula[] = [], onHub?: HubPictures): string {
  // With RETURN_DOM, DOMPurify answers with the body of a page of its own.
  const body = DOMPurify.sanitize(html, { ...PURIFY, RETURN_DOM: true }) as HTMLElement;
  placePictures(body, onHub);
  if (formulas.length) placeFormulas(body, formulas);
  return body.innerHTML;
}

/** True when sanitized HTML would show nothing, as when an output was only a script. */
export function isEmptyHtml(html: string): boolean {
  if (/<(img|svg|table|canvas)\b/i.test(html)) return false;
  return !html.replace(/<[^>]*>/g, '').trim();
}

/** LaTeX output as HTML: its formulas, and any text around them as it is. */
export function renderLatex(source: string): string {
  const { text, formulas } = takeFormulas(source, mark);
  const page = document.implementation.createHTMLDocument();
  page.body.textContent = text;
  return sanitizeHtml(page.body.innerHTML, formulas);
}

/** A model's or dataset's card as sanitized HTML. */
export function renderCard(source: string, onHub: HubPictures): string {
  const { text, formulas } = takeFormulas(source, mark);
  return sanitizeHtml(marked.parse(text, { async: false, gfm: true }), formulas, onHub);
}

/** Markdown cell source as sanitized HTML, with `attachment:` images resolved. */
export function renderMarkdown(source: string, attachments?: unknown): string {
  const { text, formulas } = takeFormulas(source, mark);
  const html = marked.parse(text, { async: false, gfm: true });
  if (!attachments || typeof attachments !== 'object' || !html.includes('attachment:')) {
    return sanitizeHtml(html, formulas);
  }
  const page = new DOMParser().parseFromString(html, 'text/html');
  for (const image of page.querySelectorAll('img[src^="attachment:"]')) {
    const name = decodeURIComponent(image.getAttribute('src')!.slice('attachment:'.length));
    const bundle = (attachments as Record<string, unknown>)[name];
    if (!bundle || typeof bundle !== 'object') continue;
    const mime = pickMime(bundle as JsonObject);
    const value = mime ? (bundle as JsonObject)[mime] : null;
    if (mime && IMAGE_TYPES.has(mime) && typeof value === 'string') {
      image.setAttribute('src', `data:${mime};base64,${value.replace(/\s/g, '')}`);
    }
  }
  return sanitizeHtml(page.body.innerHTML, formulas);
}
