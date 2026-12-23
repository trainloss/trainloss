import { describe, expect, it, vi } from 'vitest';
import type { HubModel, LocalModel } from '@shared/hub';

vi.mock('../../lib/bridge', () => ({
  invoke: async () => undefined,
  subscribe: () => () => undefined,
  errorMessage: String,
}));

const { FIRST_ENTRIES, placeOf, placesOf, resultsOf } = await import('./found');
const { parametersOnHub } = await import('./own');
const { useSearch } = await import('./store');

const NOTHING = { models: [], datasets: [], customs: [] };

function local(name: string, changes: Partial<LocalModel> = {}): LocalModel {
  return {
    source: `/models/${name}`,
    path: `/models/${name}`,
    name,
    place: 'project',
    repository: null,
    type: 'llama',
    parameters: 1000,
    bytes: 4000,
    ...changes,
  };
}

function hub(id: string, changes: Partial<HubModel> = {}): HubModel {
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

function search(text: string, items: HubModel[], exact: HubModel | null = null) {
  const state = useSearch.getInitialState();
  const lists = {
    ...state.lists,
    models: { ...state.lists.models, items, exact, state: 'ready' as const },
  };
  return { ...state, text, lists };
}

const downloaded = local('owner/wombat', {
  source: 'hf:owner/wombat',
  place: 'cache',
  repository: 'owner/wombat',
});

describe('resultsOf', () => {
  it('lists what is on this computer without a search, and nothing built in', () => {
    const found = resultsOf(search('', []), { ...NOTHING, models: [local('run-1')] }, false);
    expect(found.own.map(({ name }) => name)).toEqual(['run-1']);
  });

  it('finds built-in models by name, after the user’s own', () => {
    const library = { ...NOTHING, models: [local('my-gpt')] };
    const found = resultsOf(search('gpt', []), library, false);
    expect(found.own[0]?.name).toBe('my-gpt');
    expect(found.own.some(({ place }) => place === 'Built in')).toBe(true);
    expect(found.own).toHaveLength(FIRST_ENTRIES);
    expect(found.ownTotal).toBeGreaterThan(FIRST_ENTRIES);
    expect(resultsOf(search('gpt', []), library, true).own).toHaveLength(found.ownTotal);
  });

  it('does not list a downloaded model a second time', () => {
    const items = [hub('owner/wombat'), hub('owner/wombat-2')];
    const found = resultsOf(search('wombat', items), { ...NOTHING, models: [downloaded] }, false);
    expect(found.own.map(({ name }) => name)).toEqual(['owner/wombat']);
    expect(found.hub.map(({ item }) => item.id)).toEqual(['owner/wombat-2']);
  });

  it('counts the models it leaves out, but shows one asked for by name', () => {
    const gguf = hub('owner/wombat-gguf', { weights: null });
    const found = resultsOf(search('wombat', [hub('owner/wombat'), gguf]), NOTHING, false);
    expect(found.hidden).toBe(1);
    const named = resultsOf(search('owner/wombat-gguf', [], gguf), NOTHING, false);
    expect(named.hub.map(({ item }) => item.id)).toEqual(['owner/wombat-gguf']);
  });

  it('leaves this computer out when only the Hub knows the answer', () => {
    const state = search('', [hub('owner/wombat')]);
    const filters = { ...state.filters, models: { ...state.filters.models, license: 'mit' } };
    const found = resultsOf({ ...state, filters }, { ...NOTHING, models: [downloaded] }, false);
    expect(found.own).toEqual([]);
    expect(found.hub).toHaveLength(1);
  });
});

describe('parametersOnHub', () => {
  it('counts a built-in model from its configuration, not from its files', () => {
    // GPT-2's files hold its attention masks too, which the Hub counts.
    expect(parametersOnHub(hub('openai-community/gpt2', { parameters: 137_022_720 }))).toBe(
      124_439_808,
    );
    expect(parametersOnHub(hub('owner/wombat', { parameters: 5 }))).toBe(5);
    expect(parametersOnHub(hub('owner/wombat'))).toBeNull();
  });
});

describe('placeOf', () => {
  it('keeps a model chosen once its download moved it to this computer', () => {
    const chosen = { kind: 'models', from: 'hub', id: 'owner/wombat' } as const;
    const items = [hub('owner/other'), hub('owner/wombat')];
    const before = resultsOf(search('wombat', items), NOTHING, false);
    expect(placeOf(chosen, before)).toBe(1);
    const after = resultsOf(search('wombat', items), { ...NOTHING, models: [downloaded] }, false);
    expect(placesOf(after)[placeOf(chosen, after)]).toEqual({
      kind: 'models',
      from: 'own',
      id: 'hf:owner/wombat',
    });
    expect(placeOf({ ...chosen, id: 'owner/gone' }, after)).toBe(-1);
    expect(placeOf(null, after)).toBe(-1);
  });
});
