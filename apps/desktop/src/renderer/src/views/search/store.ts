import { create } from 'zustand';
import {
  readSearch,
  type HubDataset,
  type HubFailure,
  type HubKind,
  type HubModel,
  type HubPaper,
  type HubQuery,
  type HubTarget,
} from '@shared/hub';
import { errorMessage, invoke } from '../../lib/bridge';
import { useEditors } from '../../state/editors';
import { useHubAccess } from '../../state/hub-access';
import { noFilters, shownModels, type Filters } from './filters';

export interface Items {
  models: HubModel;
  datasets: HubDataset;
  papers: HubPaper;
}

/** The results of one kind, and what they answer. */
export interface ResultList<K extends HubKind = HubKind> {
  items: Items[K][];
  /** Where the next page starts, or null when these are all. */
  next: string | null;
  state: 'idle' | 'loading' | 'more' | 'ready' | 'failed';
  failure: HubFailure | null;
  /** The search these answer, so the page knows when they are out of date. */
  answers: string | null;
  /** What the text names in full, when the Hub did not list it among the results. */
  exact: Items[K] | null;
}

/** Something shown beside the results: on the Hub, or on this computer. */
export interface Detail {
  kind: HubKind;
  from: 'hub' | 'own';
  /** A Hub repository or arXiv number, or the `id` of an entry on this computer. */
  id: string;
}

interface SearchState {
  kind: HubKind;
  text: string;
  filters: Record<HubKind, Filters>;
  lists: { [K in HubKind]: ResultList<K> };
  /** What was last chosen among the results of each kind. */
  chosen: Record<HubKind, Detail | null>;
  /** What was shown before links were followed from it, oldest first. */
  trail: Detail[];
  /** What the details show: the last link followed, or what is chosen. */
  detail: Detail | null;
  /** In a narrow page, whether the details cover the results. */
  reading: boolean;
  /** The dataset whose download is being chosen. */
  asking: string | null;
  /** Goes up each time the search field should take the focus. */
  focus: number;
  /** The page was opened by the agent, so the focus stays where the user has it. */
  quiet: boolean;
}

const empty = <K extends HubKind>(): ResultList<K> => ({
  items: [],
  next: null,
  state: 'idle',
  failure: null,
  answers: null,
  exact: null,
});

const perKind = <T>(value: (kind: HubKind) => T): Record<HubKind, T> => ({
  models: value('models'),
  datasets: value('datasets'),
  papers: value('papers'),
});

export const useSearch = create<SearchState>()(() => ({
  kind: 'models',
  text: '',
  filters: perKind(noFilters),
  lists: { models: empty(), datasets: empty(), papers: empty() },
  chosen: perKind(() => null),
  trail: [],
  detail: null,
  reading: false,
  asking: null,
  focus: 0,
  quiet: false,
}));

const { getState: get, setState: set } = useSearch;

/** What the results already say of something, or null when it is not among them. */
export function listed<K extends HubKind>(
  { items, exact }: ResultList<K>,
  id: string,
): Items[K] | null {
  return items.find((item) => item.id === id) ?? (exact?.id === id ? exact : null);
}

/** How long typing has to pause before the Hub is asked. It allows few searches for papers. */
const PAUSE_MS: Record<HubKind, number> = { models: 250, datasets: 250, papers: 500 };
/** Pages fetched in a row while the Show menu leaves few of a page's models. */
const MAX_CHAIN = 3;
const FEW = 8;

/** The one repository or paper the text names, if it names one. */
export function exactTarget({ text, kind }: Pick<SearchState, 'text' | 'kind'>): HubTarget | null {
  return readSearch(text, kind);
}

function queryOf(kind: HubKind): HubQuery {
  const { text, filters } = get();
  const { show: _show, ...rest } = filters[kind];
  // An address is searched for by the name in it.
  const target = exactTarget({ text, kind });
  return { kind, text: target?.kind === kind ? target.id : text.trim(), ...rest };
}

/** What identifies the answer to a search. Another token gets another answer. */
const answerKey = (query: HubQuery) => JSON.stringify([query, useHubAccess.getState().changes]);

function update<K extends HubKind>(kind: K, change: Partial<ResultList<K>>): void {
  set(({ lists }) => ({ lists: { ...lists, [kind]: { ...lists[kind], ...change } } }));
}

const latest = perKind(() => 0);

async function load(kind: HubKind, more: boolean, chain = 0): Promise<void> {
  const ticket = (latest[kind] += 1);
  const query = queryOf(kind);
  const answers = answerKey(query);
  const { items: before, next } = get().lists[kind];
  update(kind, { state: more ? 'more' : 'loading', failure: null });
  const isLatest = () => latest[kind] === ticket;
  let result;
  try {
    result = await invoke('hub:search', query, more ? next : null);
  } catch (error) {
    result = { ok: false, failure: { kind: 'other', message: errorMessage(error) } } as const;
  }
  // Something newer was asked for since.
  if (!isLatest()) return;
  if (!result.ok) {
    update(kind, {
      state: 'failed',
      failure: result.failure,
      // Results of another search would look like the answer to this one.
      ...(more ? {} : { items: [], next: null, answers, exact: null }),
    });
    return;
  }
  const kept = more ? before : [];
  const seen = new Set(kept.map(({ id }) => id));
  const items = [...kept, ...result.value.items.filter(({ id }) => !seen.has(id))];
  update(kind, {
    items,
    next: result.value.next,
    state: 'ready',
    answers,
    ...(more ? {} : { exact: null }),
  } as Partial<ResultList<typeof kind>>);
  if (!more) void settleOnExact(kind, items, isLatest);
  if (kind !== 'models' || !result.value.next || chain >= MAX_CHAIN) return;
  const { show } = get().filters.models;
  const count = (list: readonly unknown[]) =>
    shownModels(list as HubModel[], show, query.text).length;
  if (count(items) - count(kept) < FEW) await load(kind, true, chain + 1);
}

const DETAILS = { models: 'hub:model', datasets: 'hub:dataset', papers: 'hub:paper' } as const;

/**
 * Chooses what the text names in full. The Hub's lists leave some repositories out, such as
 * ones that match no filter, so one that is not listed is looked up by its name.
 */
async function settleOnExact(
  kind: HubKind,
  items: readonly { id: string }[],
  isLatest: () => boolean,
): Promise<void> {
  const target = exactTarget(get());
  if (target?.kind !== kind) return;
  const same = (id: string) => id.toLowerCase() === target.id.toLowerCase();
  const listed = items.find(({ id }) => same(id));
  if (listed) {
    choose({ kind, from: 'hub', id: listed.id }, false);
    return;
  }
  const result = await invoke(DETAILS[kind], target.id).catch(() => null);
  if (!result?.ok || !isLatest()) return;
  // An old name leads to the repository's new one, which may well be listed.
  if (!items.some(({ id }) => id === result.value.id)) update(kind, { exact: result.value });
  choose({ kind, from: 'hub', id: result.value.id }, false);
}

let pause: ReturnType<typeof setTimeout> | undefined;

/** Asks the Hub for the results on screen, unless they answer the search already. */
export function searchNow(): void {
  clearTimeout(pause);
  const { kind, lists } = get();
  if (lists[kind].answers !== answerKey(queryOf(kind))) void load(kind, false);
}

export function searchMore(): void {
  const { kind, lists } = get();
  if (lists[kind].state === 'ready' && lists[kind].next) void load(kind, true);
}

/** Asks again after a failure, for the page that failed. */
export function searchAgain(): void {
  const { kind, lists } = get();
  const { items, next } = lists[kind];
  void load(kind, items.length > 0 && next !== null);
}

/** Lets go of what was chosen, so that a new search shows its own first result. */
function startOver(): void {
  set(({ chosen, kind }) => ({
    chosen: { ...chosen, [kind]: null },
    detail: null,
    trail: [],
    reading: false,
  }));
}

/** Shows a kind of result, with what was chosen among them before. */
export function showKind(kind: HubKind): void {
  if (get().kind !== kind) {
    set(({ chosen }) => ({ kind, detail: chosen[kind], trail: [], reading: false }));
  }
  searchNow();
}

export function setText(text: string): void {
  set({ text });
  const target = exactTarget(get());
  // A pasted address of a dataset belongs under Datasets, wherever it was pasted.
  if (target) set({ kind: target.kind });
  startOver();
  clearTimeout(pause);
  pause = setTimeout(searchNow, PAUSE_MS[get().kind]);
}

export function setFilters(change: Partial<Filters>): void {
  set(({ filters, kind }) => ({
    filters: { ...filters, [kind]: { ...filters[kind], ...change } },
  }));
  startOver();
  searchNow();
  // Another Show setting has the same answer from the Hub, but may leave few of it.
  const { kind, lists, filters, text } = get();
  if (kind !== 'models' || change.show === undefined || lists.models.state !== 'ready') return;
  if (shownModels(lists.models.items, filters.models.show, text).length < FEW) searchMore();
}

export function clearFilters(): void {
  set(({ filters, kind }) => ({
    filters: { ...filters, [kind]: { ...noFilters(kind), sort: filters[kind].sort } },
  }));
  startOver();
  searchNow();
}

/** Shows one of the results. `read` opens it over the results in a narrow page. */
export function choose(detail: Detail | null, read = true): void {
  set(({ chosen, kind }) => ({
    chosen: { ...chosen, [detail?.kind ?? kind]: detail },
    detail,
    trail: [],
    ...(read ? { reading: detail !== null } : {}),
  }));
}

/** Follows a link from what the details show, which Back returns to. */
export function follow(detail: Detail): void {
  set((state) => ({
    trail: state.detail ? [...state.trail, state.detail] : state.trail,
    detail,
    reading: true,
  }));
}

/** Returns to what a link was followed from, or to the results. */
export function goBack(): void {
  set(({ trail }) =>
    trail.length ? { detail: trail.at(-1)!, trail: trail.slice(0, -1) } : { reading: false },
  );
}

export interface SearchRequest {
  kind?: HubKind;
  text?: string;
  /** Lists only what is connected to a paper, model or dataset. */
  related?: string;
  /** Shows one repository or paper. */
  id?: string;
  /** Leaves the focus where it is. */
  quiet?: boolean;
}

/** Opens the Search page, on what is asked for or as it was left. */
export function openSearch({ kind, text, related, id, quiet = false }: SearchRequest = {}): void {
  const next = kind ?? get().kind;
  if (kind && kind !== get().kind) {
    set(({ chosen }) => ({ kind, detail: chosen[kind], trail: [], reading: false }));
  }
  if (related !== undefined) {
    set(({ filters }) => ({
      text: '',
      filters: { ...filters, [next]: { ...noFilters(next), related } },
    }));
    startOver();
  }
  if (text !== undefined) setText(text);
  if (id !== undefined) {
    set({ text: id });
    choose({ kind: next, from: 'hub', id });
  }
  set(({ focus }) => ({ quiet, focus: quiet ? focus : focus + 1 }));
  useEditors.getState().open({ kind: 'search' });
  searchNow();
}
