import { follows, type TextRun } from './read';

/** A run of the page's text, and where its characters are in the text that is searched. */
interface Span {
  /** Where the run starts in the text. */
  start: number;
  length: number;
  /** The run's number on the page. */
  run: number;
  /** Where the run is drawn, in the page's own units. */
  x: number;
  y: number;
  width: number;
}

/** The text of a page for searching, which lines and hyphens do not break up. */
export interface SearchText {
  text: string;
  spans: Span[];
}

/** One place the searched text is found: from `start` up to `end` in a page's text. */
export interface Match {
  page: number;
  start: number;
  end: number;
}

export interface FindOptions {
  query: string;
  matchCase: boolean;
  wholeWord: boolean;
}

/** Characters that are drawn differently from how they are typed. */
const TYPED: Record<string, string> = {
  '‘': "'",
  '’': "'",
  '“': '"',
  '”': '"',
  '‐': '-',
  '‑': '-',
  '–': '-',
  '—': '-',
  '−': '-',
};

/** The text as it would be typed: straight quotes and dashes, and letters without accents. */
export function asTyped(text: string): string {
  return text.replace(/[^\p{ASCII}]/gu, (character) => {
    const typed = TYPED[character] ?? character.normalize('NFD').replace(/\p{M}/gu, '');
    // Every character stays one character, so places in the text stay the same.
    return typed.length === character.length ? typed : character;
  });
}

/** Joins the runs of a page into the text to search. A word hyphenated at the end of a line
 * is one word again. */
export function searchText(runs: TextRun[]): SearchText {
  let text = '';
  const spans: Span[] = [];
  let previous: TextRun | null = null;
  runs.forEach((run, index) => {
    const joint = previous ? follows(previous, run) : 'direct';
    if (joint === 'line' && /\p{L}-$/u.test(text) && /^\p{Ll}/u.test(run.str)) {
      text = text.slice(0, -1);
      const last = spans[spans.length - 1];
      if (last) last.length -= 1;
    } else if (joint !== 'direct') text += ' ';
    const [, , , , x = 0, y = 0] = run.transform;
    if (run.str.length) {
      spans.push({
        start: text.length,
        length: run.str.length,
        run: index,
        x,
        y,
        width: run.width,
      });
    }
    text += asTyped(run.str);
    previous = run;
  });
  return { text, spans };
}

/** The pattern a query stands for, or null when there is nothing to look for. */
function pattern({ query, matchCase, wholeWord }: FindOptions): RegExp | null {
  if (!query.trim()) return null;
  const source = asTyped(query)
    .replace(/[\\^$.*+?()[\]{}|/]/g, '\\$&')
    // A hyphen may be the one a line ends with.
    .replace(/-/g, '-?\\s?')
    .replace(/\s+/g, '\\s+');
  const word = '[\\p{L}\\p{N}_]';
  return new RegExp(
    wholeWord ? `(?<!${word})${source}(?!${word})` : source,
    matchCase ? 'gu' : 'giu',
  );
}

/** Every place the query is found, page by page. Pages not read yet are null. */
export function findMatches(pages: (SearchText | null)[], options: FindOptions): Match[] {
  const wanted = pattern(options);
  if (!wanted) return [];
  const matches: Match[] = [];
  pages.forEach((page, index) => {
    for (const found of page?.text.matchAll(wanted) ?? []) {
      if (!found[0]) continue;
      matches.push({ page: index + 1, start: found.index, end: found.index + found[0].length });
    }
  });
  return matches;
}

/** The run that draws the character at a place in the text, or the nearest one before it. */
function spanAt(spans: Span[], place: number): Span | null {
  let low = 0;
  let high = spans.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (spans[middle]!.start <= place) low = middle + 1;
    else high = middle;
  }
  return spans[low - 1] ?? null;
}

/** Where a match starts and ends, as runs of the page and characters in them. */
export function matchRuns(
  page: SearchText,
  match: Match,
): { from: { run: number; offset: number }; to: { run: number; offset: number } } | null {
  const first = spanAt(page.spans, match.start);
  const last = spanAt(page.spans, match.end - 1);
  if (!first || !last) return null;
  return {
    from: { run: first.run, offset: Math.min(match.start - first.start, first.length) },
    to: { run: last.run, offset: Math.min(match.end - last.start, last.length) },
  };
}

/** Where a match starts on its page, in the page's own units. */
export function matchPoint(page: SearchText, match: Match): { x: number; y: number } | null {
  const span = spanAt(page.spans, match.start);
  if (!span) return null;
  const share = Math.min(1, (match.start - span.start) / Math.max(1, span.length));
  return { x: span.x + span.width * share, y: span.y };
}
