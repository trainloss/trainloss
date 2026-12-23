import type { HubDataset, HubKind, HubModel, HubPaper } from '@shared/hub';
import { shownModels } from './filters';
import { matchingEntries, ownEntries, type Library, type OwnEntry } from './own';
import type { Detail, useSearch } from './store';

/** Entries on this computer shown before "Show all". */
export const FIRST_ENTRIES = 5;

type SearchState = ReturnType<typeof useSearch.getState>;

export type HubResultItem =
  | { kind: 'models'; item: HubModel }
  | { kind: 'datasets'; item: HubDataset }
  | { kind: 'papers'; item: HubPaper };

/** What the list shows, in the order the arrow keys go through it. */
export interface Found {
  /** Entries on this computer that are shown, and how many there are. */
  own: OwnEntry[];
  ownTotal: number;
  hub: HubResultItem[];
  /** Models the Hub gave that the Show menu leaves out. */
  hidden: number;
  /** Every entry of this kind, for finding a chosen one. */
  entries: OwnEntry[];
}

export function resultsOf(
  { kind, text, filters, lists }: Pick<SearchState, 'kind' | 'text' | 'filters' | 'lists'>,
  library: Library,
  expanded: boolean,
): Found {
  const entries = ownEntries(kind, library);
  const matching = matchingEntries(entries, text, filters[kind]);
  const own = expanded ? matching : matching.slice(0, FIRST_ENTRIES);
  // What is shown as being here is not listed a second time.
  const here = new Set(own.flatMap(({ hub }) => hub ?? []));
  const items = itemsOf(kind, lists, filters.models.show, text);
  return {
    own,
    ownTotal: matching.length,
    hub: items.shown.filter(({ item }) => !here.has(item.id)),
    hidden: items.hidden,
    entries,
  };
}

function itemsOf(
  kind: HubKind,
  lists: SearchState['lists'],
  show: SearchState['filters']['models']['show'],
  text: string,
): { shown: HubResultItem[]; hidden: number } {
  switch (kind) {
    case 'models': {
      const { items, exact } = lists.models;
      const shown = shownModels(items, show, text);
      // A model asked for by name is shown whatever it is.
      const all = exact ? [exact, ...shown] : shown;
      return {
        shown: all.map((item) => ({ kind, item })),
        hidden: items.length - shown.length,
      };
    }
    case 'datasets': {
      const { items, exact } = lists.datasets;
      return {
        shown: (exact ? [exact, ...items] : items).map((item) => ({ kind, item })),
        hidden: 0,
      };
    }
    case 'papers': {
      const { items, exact } = lists.papers;
      return {
        shown: (exact ? [exact, ...items] : items).map((item) => ({ kind, item })),
        hidden: 0,
      };
    }
  }
}

/** The results as places the arrow keys go to. */
export function placesOf({ own, hub }: Pick<Found, 'own' | 'hub'>): Detail[] {
  return [
    ...own.map(({ kind, id }): Detail => ({ kind, from: 'own', id })),
    ...hub.map(({ kind, item }): Detail => ({ kind, from: 'hub', id: item.id })),
  ];
}

export function sameDetail(a: Detail | null, b: Detail | null): boolean {
  return a?.kind === b?.kind && a?.from === b?.from && a?.id === b?.id;
}

/**
 * Where a choice is in the list. A model chosen on the Hub moves to this computer once it is
 * downloaded, and stays chosen there.
 */
export function placeOf(detail: Detail | null, { own, hub }: Pick<Found, 'own' | 'hub'>): number {
  if (!detail) return -1;
  const places = placesOf({ own, hub });
  const at = places.findIndex((place) => sameDetail(place, detail));
  if (at >= 0 || detail.from === 'own') return at;
  return own.findIndex((entry) => entry.kind === detail.kind && entry.hub === detail.id);
}

/** The id of a result's row in the page, which the search field points at. */
export function rowId({ kind, from, id }: Detail): string {
  return `result-${kind}-${from}-${id}`;
}
