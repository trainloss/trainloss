import type { PdfSource } from '@shared/papers';
import { invoke } from '../../lib/bridge';

/** The PDF's bytes: a file in the project, or a paper's copy, downloaded the first time. */
export function readPdf(source: PdfSource): Promise<Uint8Array> {
  return source.kind === 'file'
    ? invoke('fs:readBytes', source.path)
    : invoke('papers:read', source.ref);
}

/** A run of text on a page, as pdf.js gives it. */
export interface TextRun {
  str: string;
  /** [a, b, c, d, x, y]: the run's scale and where its baseline starts. */
  transform: number[];
  width: number;
  hasEOL: boolean;
}

/**
 * One page's text from its runs. pdf.js splits lines into runs that may break inside a
 * word, so a space goes in only where the gap between runs is wide enough to be one, and
 * a new line where the baseline moves.
 */
export function pageText(runs: TextRun[]): string {
  let text = '';
  let end: number | null = null;
  let baseline: number | null = null;
  for (const run of runs) {
    const [a = 1, b = 0, c = 0, d = 1, x = 0, y = 0] = run.transform;
    const size = Math.hypot(c, d) || Math.hypot(a, b) || 10;
    if (baseline !== null && Math.abs(y - baseline) > size * 0.5) {
      if (!text.endsWith('\n')) text += '\n';
    } else if (
      end !== null &&
      x - end > size * 0.15 &&
      !text.endsWith(' ') &&
      !text.endsWith('\n') &&
      !run.str.startsWith(' ')
    ) {
      text += ' ';
    }
    text += run.str;
    end = x + run.width;
    baseline = y;
    if (run.hasEOL) {
      text += '\n';
      end = null;
    }
  }
  return text
    .replace(/[ \t]+\n/g, '\n')
    .replace(/ {2,}/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

/**
 * The PDF's text from a page on, page by page, up to about `maxCharacters`, with a note
 * of where the next read should start.
 */
export async function pdfText(
  source: PdfSource,
  first: number,
  maxCharacters: number,
): Promise<string> {
  const [bytes, pdfjs] = await Promise.all([readPdf(source), import('./pdfjs')]);
  const task = pdfjs.getDocument({ data: bytes.slice(), ...pdfjs.pdfOptions() });
  try {
    const document = await task.promise;
    const total = document.numPages;
    if (first > total) throw new Error(`The PDF has ${total} pages`);
    const parts: string[] = [];
    let used = 0;
    let last = first - 1;
    for (let number = first; number <= total; number += 1) {
      const page = await document.getPage(number);
      const content = await page.getTextContent();
      const runs: TextRun[] = content.items.flatMap((item) => ('str' in item ? [item] : []));
      const text = pageText(runs) || '[No text on this page: it may be a scanned image.]';
      page.cleanup();
      const block = `[Page ${number}]\n${text}`;
      if (parts.length && used + block.length > maxCharacters) break;
      parts.push(
        block.length > maxCharacters
          ? `${block.slice(0, maxCharacters)}\n[The page goes on.]`
          : block,
      );
      used += block.length;
      last = number;
    }
    const where =
      last < total
        ? `Pages ${first} to ${last} of ${total}. Read on from page ${last + 1}.`
        : `Pages ${first} to ${last} of ${total}, the end of the PDF.`;
    return `${parts.join('\n\n')}\n\n[${where}]`;
  } finally {
    await task.destroy();
  }
}
