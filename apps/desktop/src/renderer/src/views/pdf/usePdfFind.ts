import {
  useCallback,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
  type RefObject,
} from 'react';
import { matchesBinding } from '../../commands/keybindings';
import { useTabState } from '../../state/tab-memory';
import { modalOpen } from '../../ui/modal';
import {
  findMatches,
  matchPoint,
  matchRuns,
  searchText,
  type FindOptions,
  type Match,
  type SearchText,
} from './find';
import type { PDFDocumentProxy } from './pdfjs';

/** Pages read so far are shown at most this often, in milliseconds. */
const PUBLISH_MS = 150;
/** The names of the highlights, which text-layer.css colors. */
const FOUND = 'pdf-found';
const CURRENT = 'pdf-found-current';

interface PageTexts {
  of: PDFDocumentProxy | null;
  /** By page; null until the page is read. */
  pages: (SearchText | null)[];
  done: boolean;
}

/**
 * Reads the text of the pages still missing from `pages`, from `first` on and around to it.
 * `publish` gets them as they come, until `isCancelled` says so.
 */
async function readTexts(
  pdf: PDFDocumentProxy,
  pages: (SearchText | null)[],
  first: number,
  publish: (pages: (SearchText | null)[], done: boolean) => void,
  isCancelled: () => boolean,
): Promise<void> {
  let published = performance.now();
  for (let step = 0; step < pages.length; step += 1) {
    const index = (first - 1 + step) % pages.length;
    if (pages[index]) continue;
    try {
      const page = await pdf.getPage(index + 1);
      const { items } = await page.getTextContent({ includeMarkedContent: true });
      pages[index] = searchText(items.flatMap((item) => ('str' in item ? [item] : [])));
    } catch {
      pages[index] = { text: '', spans: [] };
    }
    if (isCancelled()) return;
    if (performance.now() - published > PUBLISH_MS) {
      published = performance.now();
      publish([...pages], false);
    }
  }
  publish(pages, true);
}

/** The text of every page, read once it is wanted. */
function usePageTexts(document: PDFDocumentProxy | null, wanted: boolean, shown: number) {
  const [texts, setTexts] = useState<PageTexts>({ of: null, pages: [], done: false });
  const begin = useEffectEvent((pdf: PDFDocumentProxy, isCancelled: () => boolean) => {
    const pages = texts.of === pdf ? [...texts.pages] : new Array<null>(pdf.numPages).fill(null);
    void readTexts(
      pdf,
      pages,
      shown,
      (read, done) => setTexts({ of: pdf, pages: read, done }),
      isCancelled,
    );
  });
  useEffect(() => {
    if (!document || !wanted) return;
    let cancelled = false;
    begin(document, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [document, wanted]);
  return texts.of === document ? texts : null;
}

/** Marks matches in the text laid over the pages that are drawn. */
function highlight(
  layers: ReadonlyMap<number, HTMLElement[]>,
  pages: (SearchText | null)[],
  matches: Match[],
  current: Match | null,
): void {
  const found: Range[] = [];
  const shown: Range[] = [];
  for (const match of matches) {
    const runs = layers.get(match.page);
    const text = pages[match.page - 1];
    const place = runs && text ? matchRuns(text, match) : null;
    const from = place && runs?.[place.from.run]?.firstChild;
    const to = place && runs?.[place.to.run]?.firstChild;
    if (!from || !to) continue;
    const range = new Range();
    range.setStart(from, place.from.offset);
    range.setEnd(to, place.to.offset);
    (match === current ? shown : found).push(range);
  }
  CSS.highlights.set(FOUND, new Highlight(...found));
  CSS.highlights.set(CURRENT, new Highlight(...shown));
}

/**
 * Finding text in a PDF: the query, its matches on every page, the one shown and the ways
 * to move between them. Matches are marked on the pages as those are drawn.
 */
export function usePdfFind({
  document,
  scroller,
  page,
  scale,
  rotation,
}: {
  document: PDFDocumentProxy | null;
  scroller: RefObject<HTMLDivElement | null>;
  /** The page shown, where a search starts. */
  page: number;
  scale: number;
  rotation: number;
}) {
  const [open, setOpen] = useTabState('find.open', false);
  /** Counts the times the bar was asked for, each of which puts the cursor in it. */
  const [asked, setAsked] = useState(0);
  const [options, setOptions] = useTabState<FindOptions>('find', {
    query: '',
    matchCase: false,
    wholeWord: false,
  });
  const texts = usePageTexts(document, open, page);
  const matches = useMemo(
    () => (open && texts ? findMatches(texts.pages, options) : []),
    [open, texts, options],
  );

  // The match shown is the first from here on, so it stays as more of the query is typed.
  const [from, setFrom] = useTabState('find.from', { page, start: 0 });
  const done = texts?.done ?? false;
  const index = useMemo(() => {
    const next = matches.findIndex(
      (match) => match.page > from.page || (match.page === from.page && match.start >= from.start),
    );
    return next < 0 && done && matches.length ? 0 : next;
  }, [matches, from, done]);
  const current = matches[index] ?? null;

  // Typing and moving on scroll to the match, unless it is in sight already. Coming back to
  // the tab does not.
  const [moves, setMoves] = useState(0);
  const moved = () => setMoves((times) => times + 1);
  const revealed = useRef(0);
  const reveal = useEffectEvent(async () => {
    const text = current && texts?.pages[current.page - 1];
    const point = text && matchPoint(text, current);
    if (!document || !current || !point) return;
    const viewport = (await document.getPage(current.page)).getViewport({ scale, rotation });
    const root = scroller.current;
    const host = root?.querySelector(`[data-host="${current.page}"]`);
    if (!root || !host) return;
    const [x, y] = viewport.convertToViewportPoint(point.x, point.y) as [number, number];
    const view = root.getBoundingClientRect();
    const box = host.getBoundingClientRect();
    const top = box.top - view.top + y;
    const left = box.left - view.left + x;
    const down = top < 40 || top > root.clientHeight - 40 ? top - root.clientHeight * 0.35 : 0;
    const across = left < 20 || left > root.clientWidth - 80 ? left - root.clientWidth * 0.35 : 0;
    root.scrollBy({ top: down, left: across, behavior: 'instant' });
  });
  useEffect(() => {
    if (!current || revealed.current === moves) return;
    revealed.current = moves;
    void reveal();
  }, [moves, current]);

  // Pages are drawn as they come near the view; the text of each is marked then.
  const layers = useRef(new Map<number, HTMLElement[]>());
  const [drawn, setDrawn] = useState(0);
  const onText = useCallback((number: number, runs: HTMLElement[]) => {
    layers.current.set(number, runs);
    setDrawn((value) => value + 1);
  }, []);
  useEffect(() => {
    highlight(layers.current, texts?.pages ?? [], matches, current);
  }, [texts, matches, current, drawn]);
  useEffect(
    () => () => {
      CSS.highlights.delete(FOUND);
      CSS.highlights.delete(CURRENT);
    },
    [],
  );

  const step = (direction: 1 | -1) => {
    if (!matches.length) return;
    const next = index < 0 ? 0 : (index + direction + matches.length) % matches.length;
    setFrom({ page: matches[next]!.page, start: matches[next]!.start });
    moved();
  };
  const show = () => {
    // Text selected on a page is what to look for, as in the code editor.
    const selection = window.getSelection();
    const selected = selection?.toString().trim() ?? '';
    const onPage = selection?.anchorNode && scroller.current?.contains(selection.anchorNode);
    if (onPage && selected && !selected.includes('\n')) setOptions({ ...options, query: selected });
    if (!open) setFrom({ page, start: 0 });
    setOpen(true);
    setAsked((times) => times + 1);
    moved();
  };

  const onKey = useEffectEvent((event: KeyboardEvent) => {
    const target = event.target instanceof Element ? event.target : null;
    if (event.defaultPrevented || modalOpen() || target?.closest('.xterm, .cm-editor')) return;
    if (matchesBinding(event, 'Mod+F')) show();
    else if (open && (matchesBinding(event, 'F3') || matchesBinding(event, 'Mod+G'))) step(1);
    else if (open && (matchesBinding(event, 'Shift+F3') || matchesBinding(event, 'Mod+Shift+G')))
      step(-1);
    else return;
    event.preventDefault();
  });
  useEffect(() => {
    const listener = (event: KeyboardEvent) => onKey(event);
    window.addEventListener('keydown', listener);
    return () => window.removeEventListener('keydown', listener);
  }, []);

  return {
    open,
    asked,
    options,
    setOptions: (next: FindOptions) => {
      setOptions(next);
      moved();
    },
    /** The number of the match shown, from 0; -1 when there is none yet. */
    index,
    total: matches.length,
    /** False while pages are still being read. */
    done,
    next: () => step(1),
    previous: () => step(-1),
    show,
    close: () => setOpen(false),
    /** Called with the elements of a page's text once they are laid over it. */
    onText,
  };
}

export type PdfFind = ReturnType<typeof usePdfFind>;
