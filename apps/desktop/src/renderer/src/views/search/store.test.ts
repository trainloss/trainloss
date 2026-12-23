import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { HubModel, HubQuery, HubResult } from '@shared/hub';

type Call = [channel: string, ...args: unknown[]];
const main = vi.hoisted(() => ({
  calls: [] as Call[],
  answer: (async () => undefined) as (...call: Call) => Promise<unknown>,
}));
vi.mock('../../lib/bridge', () => ({
  invoke: (...call: Call) => {
    main.calls.push(call);
    return main.answer(...call);
  },
  subscribe: () => () => undefined,
  errorMessage: (error: unknown) => (error instanceof Error ? error.message : String(error)),
}));

const store = await import('./store');
const { useHubAccess, hubAccessChanged } = await import('../../state/hub-access');
const { useSearch } = store;

const state = () => useSearch.getState();
const searches = () =>
  main.calls.filter(([channel]) => channel === 'hub:search').map(([, query]) => query as HubQuery);
const settle = () => vi.advanceTimersByTimeAsync(1);

function model(id: string, changes: Partial<HubModel> = {}): HubModel {
  return {
    id,
    task: null,
    license: null,
    downloads: 0,
    likes: 0,
    updated: null,
    gated: false,
    parameters: null,
    bytes: null,
    type: 'llama',
    weights: 'safetensors',
    quantized: false,
    ...changes,
  };
}

const page = (items: { id: string }[], next: string | null = null): HubResult<unknown> => ({
  ok: true,
  value: { items, next },
});

beforeEach(() => {
  vi.useFakeTimers();
  useSearch.setState(useSearch.getInitialState(), true);
  useHubAccess.setState({ changes: 0 });
  main.calls.length = 0;
  main.answer = async (channel) =>
    channel === 'hub:search' ? page([]) : { ok: false, failure: { kind: 'missing', message: '' } };
});

describe('searching', () => {
  it('asks once typing pauses, for the text as it then is', async () => {
    store.setText('t');
    await vi.advanceTimersByTimeAsync(100);
    store.setText('tiny');
    await vi.advanceTimersByTimeAsync(249);
    expect(searches()).toEqual([]);
    await vi.advanceTimersByTimeAsync(1);
    expect(searches().map(({ text }) => text)).toEqual(['tiny']);
  });

  it('does not ask again for what is on screen', async () => {
    store.searchNow();
    await settle();
    store.showKind('datasets');
    await settle();
    store.showKind('models');
    await settle();
    expect(searches().map(({ kind }) => kind)).toEqual(['models', 'datasets']);
    // Another token shows other repositories.
    hubAccessChanged();
    store.searchNow();
    expect(searches()).toHaveLength(3);
  });

  it('drops an answer that comes after a newer search', async () => {
    const waiting: ((value: unknown) => void)[] = [];
    main.answer = () => new Promise((resolve) => waiting.push(resolve));
    store.setText('first');
    await vi.advanceTimersByTimeAsync(300);
    store.setText('second');
    await vi.advanceTimersByTimeAsync(300);
    waiting[1]!(page([model('a/second')]));
    await settle();
    waiting[0]!(page([model('a/first')]));
    await settle();
    expect(state().lists.models.items.map(({ id }) => id)).toEqual(['a/second']);
  });

  it('goes on to the next pages while few of the models can be opened', async () => {
    const pages: Record<string, HubResult<unknown>> = {
      '': page([model('a/1'), model('a/gguf', { weights: null })], 'p2'),
      p2: page(
        Array.from({ length: 9 }, (_, n) => model(`b/${n}`)),
        'p3',
      ),
    };
    main.answer = async (_channel, _query, cursor) => pages[(cursor as string | null) ?? '']!;
    store.searchNow();
    await vi.advanceTimersByTimeAsync(10);
    // The second page has enough, so the third waits for the list to be scrolled.
    expect(main.calls.map(([, , cursor]) => cursor)).toEqual([null, 'p2']);
    expect(state().lists.models.items).toHaveLength(11);
    expect(state().lists.models.next).toBe('p3');
  });

  it('keeps the results when only the next page fails, and asks for that page again', async () => {
    main.answer = async () =>
      page(
        Array.from({ length: 9 }, (_, n) => model(`a/${n}`)),
        'p2',
      );
    store.searchNow();
    await settle();
    main.answer = async () => ({
      ok: false,
      failure: { kind: 'offline', message: 'No connection' },
    });
    store.searchMore();
    await settle();
    expect(state().lists.models).toMatchObject({ state: 'failed', next: 'p2' });
    expect(state().lists.models.items).toHaveLength(9);
    store.searchAgain();
    expect(main.calls.at(-1)?.[2]).toBe('p2');
  });
});

describe('what the text names in full', () => {
  it('shows a pasted dataset under Datasets', async () => {
    main.answer = async (channel) =>
      channel === 'hub:search' ? page([{ id: 'roneneldan/TinyStories' }]) : undefined;
    store.setText('https://huggingface.co/datasets/roneneldan/TinyStories/viewer');
    expect(state().kind).toBe('datasets');
    await vi.advanceTimersByTimeAsync(300);
    expect(searches()[0]).toMatchObject({ kind: 'datasets', text: 'roneneldan/TinyStories' });
    expect(state().detail).toEqual({ kind: 'datasets', from: 'hub', id: 'roneneldan/TinyStories' });
  });

  it('looks up a repository the list leaves out', async () => {
    main.answer = async (channel) =>
      channel === 'hub:search' ? page([]) : { ok: true, value: model('owner/Name') };
    store.setText('owner/name');
    await vi.advanceTimersByTimeAsync(300);
    expect(main.calls.at(-1)).toEqual(['hub:model', 'owner/name']);
    expect(state().lists.models.exact?.id).toBe('owner/Name');
    expect(state().detail?.id).toBe('owner/Name');
  });
});

describe('what is shown', () => {
  const detail = (id: string) => ({ kind: 'models', from: 'hub', id }) as const;

  it('goes back along the links that were followed', () => {
    store.choose(detail('a/first'));
    store.follow(detail('a/base'));
    store.follow({ kind: 'papers', from: 'hub', id: '2305.07759' });
    store.goBack();
    expect(state().detail?.id).toBe('a/base');
    store.goBack();
    expect(state()).toMatchObject({ detail: detail('a/first'), trail: [], reading: true });
    // From there, a narrow page goes back to the results.
    store.goBack();
    expect(state()).toMatchObject({ detail: detail('a/first'), reading: false });
  });

  it('starts a new search from its own first result', () => {
    store.choose(detail('a/first'));
    store.setText('other');
    expect(state()).toMatchObject({ detail: null, reading: false });
  });

  it('remembers what was chosen in each kind', async () => {
    store.choose(detail('a/first'));
    store.showKind('papers');
    expect(state().detail).toBeNull();
    store.showKind('models');
    expect(state().detail?.id).toBe('a/first');
    await settle();
  });

  it('opens on what is connected to something, without the filters set before', async () => {
    store.setFilters({ license: 'mit' });
    store.setText('tiny');
    store.openSearch({ kind: 'models', related: 'dataset:roneneldan/TinyStories' });
    await settle();
    expect(state().filters.models).toMatchObject({
      license: null,
      related: 'dataset:roneneldan/TinyStories',
    });
    expect(state().text).toBe('');
    expect(searches().at(-1)).toMatchObject({
      text: '',
      related: 'dataset:roneneldan/TinyStories',
    });
  });

  it('leaves the focus alone when the agent opens the page', () => {
    store.openSearch({ kind: 'papers', id: '2305.07759', quiet: true });
    expect(state()).toMatchObject({ kind: 'papers', focus: 0, quiet: true });
    store.openSearch();
    expect(state()).toMatchObject({ focus: 1, quiet: false });
  });
});
