import { useCallback, useEffect, useRef, useState } from 'react';
import { ROWS_PER_PAGE, type TablePage } from '@shared/hub';

export interface RowsState<F> {
  page: TablePage | null;
  /** The first row shown, from 0. */
  offset: number;
  /** What the rows are searched for, as typed. */
  text: string;
  loading: boolean;
  failure: F | null;
  goTo(offset: number): void;
  search(text: string): void;
  retry(): void;
}

/** What loading a page gives: the page, or a failure for the caller to explain. */
export type RowsAnswer<F> = { ok: true; value: TablePage } | { ok: false; failure: F };

/** How long typing has to pause before the rows are searched. */
const PAUSE_MS = 350;

/**
 * Pages through the rows of a table called `name`; null has none yet. A page stays in view
 * until the next one is there.
 */
export function useRows<F>(
  name: string | null,
  load: (offset: number, text: string) => Promise<RowsAnswer<F>>,
): RowsState<F> {
  const [place, setPlace] = useState({ name, offset: 0, text: '' });
  const [answer, setAnswer] = useState<{ key: string; result: RowsAnswer<F> } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const typed = useRef(false);
  // Another table starts from its first row.
  const current = place.name === name ? place : { name, offset: 0, text: '' };
  const { offset, text } = current;
  const key = name === null ? null : JSON.stringify([name, offset, text.trim(), attempt]);

  useEffect(() => {
    if (key === null) return;
    let cancelled = false;
    const timer = setTimeout(
      () => {
        typed.current = false;
        load(offset, text.trim()).then((result) => {
          if (!cancelled) setAnswer({ key, result });
        });
      },
      typed.current ? PAUSE_MS : 0,
    );
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
    // The key covers the table, the place in it and the search.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  // The last page of the same table stays up while the next one loads.
  const [shown, setShown] = useState<{ name: string | null; page: TablePage } | null>(null);
  if (answer?.key === key && answer?.result.ok && shown?.page !== answer.result.value) {
    setShown({ name, page: answer.result.value });
  }

  return {
    page: shown?.name === name ? (shown?.page ?? null) : null,
    offset,
    text,
    loading: key !== null && answer?.key !== key,
    failure: answer && answer.key === key && !answer.result.ok ? answer.result.failure : null,
    goTo: useCallback((next) => setPlace({ name, offset: Math.max(0, next), text }), [name, text]),
    search: useCallback(
      (next) => {
        typed.current = true;
        setPlace({ name, offset: 0, text: next });
      },
      [name],
    ),
    retry: useCallback(() => setAttempt((value) => value + 1), []),
  };
}

/** The first row of the page a row is on, both counted from 0. */
export function pageOf(row: number, total: number | null): number {
  const last = total === null ? row : Math.max(0, Math.min(row, total - 1));
  return Math.floor(last / ROWS_PER_PAGE) * ROWS_PER_PAGE;
}
