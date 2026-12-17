import DOMPurify from 'dompurify';
import { marked } from 'marked';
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

export function sanitizeHtml(html: string): string {
  return DOMPurify.sanitize(html, PURIFY);
}

/** True when sanitized HTML would show nothing, as when an output was only a script. */
export function isEmptyHtml(html: string): boolean {
  if (/<(img|svg|table|canvas)\b/i.test(html)) return false;
  return !html.replace(/<[^>]*>/g, '').trim();
}

/** Markdown cell source as sanitized HTML, with `attachment:` images resolved. */
export function renderMarkdown(source: string, attachments?: unknown): string {
  const html = marked.parse(source, { async: false, gfm: true });
  if (!attachments || typeof attachments !== 'object' || !html.includes('attachment:')) {
    return sanitizeHtml(html);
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
  return sanitizeHtml(page.body.innerHTML);
}
