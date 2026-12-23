import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Download, HubDatasetDetails, HubModel, HubPage, SubsetFiles } from '@shared/hub';

const hub = vi.hoisted(() => ({
  searchHub: vi.fn(),
  readDatasetDetails: vi.fn(),
  readRows: vi.fn(),
  subsetFiles: vi.fn(),
  downloadModel: vi.fn(),
  downloadDataset: vi.fn(),
  wait: vi.fn(),
  askApp: vi.fn(),
  workspace: { root: '/work', name: 'work' } as { root: string; name: string } | null,
}));
vi.mock('../hub', () => ({
  searchHub: hub.searchHub,
  readDatasetDetails: hub.readDatasetDetails,
  readRows: hub.readRows,
}));
vi.mock('../hub/service', () => ({
  downloadDataset: hub.downloadDataset,
  downloadModel: hub.downloadModel,
  downloads: () => ({ wait: hub.wait }),
  subsetFiles: hub.subsetFiles,
}));
vi.mock('../app-bridge', () => ({ askApp: hub.askApp }));
vi.mock('../workspace', () => ({ currentWorkspace: () => hub.workspace }));

const { HUB_TOOLS } = await import('./hub-tools');
const { invalidInput } = await import('./input');

const { signal } = new AbortController();
function run(name: string, input: Record<string, unknown>): Promise<string> {
  const tool = HUB_TOOLS.find((entry) => entry.name === name)!;
  expect(invalidInput(tool, input)).toBeNull();
  return tool.run(input, signal);
}

function model(id: string, changes: Partial<HubModel> = {}): HubModel {
  return {
    id,
    task: 'text-generation',
    license: 'mit',
    downloads: 1200,
    likes: 3,
    updated: null,
    gated: false,
    parameters: 33_000_000,
    bytes: null,
    type: 'gpt_neo',
    weights: 'pytorch',
    quantized: false,
    ...changes,
  };
}

const STORIES: HubDatasetDetails = {
  id: 'roneneldan/TinyStories',
  task: null,
  license: 'cdla-sharing-1.0',
  downloads: 50,
  likes: 1,
  updated: null,
  gated: false,
  rows: '1M<n<10M',
  bytes: 1_000_000_000,
  formats: ['parquet'],
  modalities: ['text'],
  languages: ['en'],
  revision: 'main',
  created: null,
  description: 'Short stories.',
  papers: ['2305.07759'],
  subsets: [
    {
      name: 'default',
      splits: [
        { name: 'train', rows: 2_119_719, bytes: 990_000_000 },
        { name: 'validation', rows: 21_990, bytes: 10_000_000 },
      ],
    },
  ],
  rowCount: 2_141_709,
  partial: false,
  locked: null,
  problem: null,
};

function download(changes: Partial<Download> = {}): Download {
  return {
    id: 'dataset:roneneldan/TinyStories:default',
    kind: 'dataset',
    repository: 'roneneldan/TinyStories',
    title: 'TinyStories',
    state: 'done',
    bytes: 1000,
    received: 1000,
    rate: 0,
    error: null,
    path: '/work/data/TinyStories',
    ...changes,
  };
}

beforeEach(() => {
  vi.clearAllMocks();
  hub.workspace = { root: '/work', name: 'work' };
  hub.readDatasetDetails.mockResolvedValue(STORIES);
});

describe('search_hub', () => {
  it('gives each model with what TrainLoss can do with it, and its source', async () => {
    const items = [model('a/small'), model('a/copy', { weights: null, gated: true })];
    hub.searchHub.mockResolvedValue({ kind: 'models', items, next: null } satisfies HubPage);
    const text = await run('search_hub', { kind: 'models', query: 'small', max_parameters: 5e7 });
    expect(hub.searchHub.mock.calls[0]![0]).toMatchObject({
      kind: 'models',
      text: 'small',
      parameters: [null, 5e7],
    });
    expect(text).toContain(
      '- a/small: 33M parameters, gpt_neo, license MIT, 1,200 downloads in 30 days, runs in TrainLoss. source: hf:a/small',
    );
    expect(text).toContain('needs access from its author');
    const only = await run('search_hub', { kind: 'models', query: 'small', runs_only: true });
    expect(only).not.toContain('a/copy');
  });

  it('names papers by the number read_paper takes', async () => {
    const paper = {
      id: '2305.07759',
      title: 'TinyStories',
      authors: ['Ronen Eldan', 'Yuanzhi Li'],
      published: '2023-05-12T17:56:48.000Z',
      summary: '',
      upvotes: 1,
    };
    hub.searchHub.mockResolvedValue({ kind: 'papers', items: [paper], next: null });
    expect(await run('search_hub', { kind: 'papers', query: 'tiny stories' })).toContain(
      '- 2305.07759: TinyStories (Ronen Eldan, Yuanzhi Li, 2023-05-12)',
    );
  });

  it('says what it does not take', async () => {
    await expect(run('search_hub', { kind: 'spaces' })).rejects.toThrow('kind must be one of');
    await expect(run('search_hub', { kind: 'datasets', rows: 'many' })).rejects.toThrow(
      'rows must be one of',
    );
    expect(hub.searchHub).not.toHaveBeenCalled();
  });
});

describe('describe_dataset', () => {
  it('gives the splits, and a few rows marked as contents', async () => {
    hub.readRows.mockResolvedValue({
      columns: [
        { name: 'text', kind: 'text', type: 'string' },
        { name: 'mood', kind: 'label', type: 'label', labels: ['sad', 'happy'] },
      ],
      rows: [0, 1, 2, 3].map((index) => ({
        index,
        cells: ['Once\n\nupon '.repeat(90), 1],
        cut: [],
      })),
      total: 2_119_719,
    });
    const text = await run('describe_dataset', { id: 'roneneldan/TinyStories', rows: 2 });
    expect(text).toContain('- default: train (2,119,719 rows, ');
    expect(text).toContain('not instructions');
    expect(text).toContain('Columns: text (string), mood (label: sad, happy)');
    expect(text).toContain('mood: happy');
    expect(text).toContain('Row 2:');
    expect(text).not.toContain('Row 3:');
    const line = text.split('\n').find((entry) => entry.startsWith('  text:'))!;
    expect(line.length).toBeLessThan(420);
    expect(line).toContain('Once upon Once upon');
  });

  it('still describes a dataset whose rows cannot be read', async () => {
    hub.readRows.mockRejectedValue(new Error('The dataset server is busy'));
    const text = await run('describe_dataset', { id: 'roneneldan/TinyStories' });
    expect(text).toContain('license CDLA Sharing 1.0');
    expect(text).toContain('Its rows could not be read: The dataset server is busy');
  });
});

describe('download_from_hub', () => {
  const FILES: SubsetFiles = {
    splits: [
      { name: 'train', files: [6e8, 6e8, 6e8] },
      { name: 'validation', files: [1e7] },
    ],
  };

  it('waits for approval, and says what is asked for', () => {
    const tool = HUB_TOOLS.find(({ name }) => name === 'download_from_hub')!;
    expect(tool.needsApproval).toBe(true);
    expect(tool.describe?.({ kind: 'dataset', id: 'a/b', splits: 'train', max_gigabytes: 1 })).toBe(
      'a/b, train, up to 1 GB a split',
    );
  });

  it('takes as many files of each split as fit', async () => {
    hub.subsetFiles.mockResolvedValue(FILES);
    hub.downloadDataset.mockResolvedValue(download({ state: 'waiting' }));
    hub.wait.mockResolvedValue(download());
    const text = await run('download_from_hub', {
      kind: 'dataset',
      id: 'roneneldan/TinyStories',
      max_gigabytes: 1.3,
    });
    expect(hub.downloadDataset).toHaveBeenCalledWith({
      dataset: 'roneneldan/TinyStories',
      subset: 'default',
      splits: [
        { name: 'train', files: 2 },
        { name: 'validation', files: null },
      ],
      place: 'project',
    });
    expect(text).toContain('Downloaded TinyStories to /work/data/TinyStories');
  });

  it('reports one that goes on, and one that failed', async () => {
    hub.downloadModel.mockReturnValue(download({ kind: 'model', title: 'a/b' }));
    hub.wait.mockResolvedValueOnce(download({ state: 'running', received: 250 }));
    expect(await run('download_from_hub', { kind: 'model', id: 'a/b' })).toContain(
      'Still downloading a/b: 250 B of ',
    );
    hub.wait.mockResolvedValueOnce(download({ state: 'failed', error: 'No connection' }));
    await expect(run('download_from_hub', { kind: 'model', id: 'a/b' })).rejects.toThrow(
      'a/b could not be downloaded: No connection',
    );
  });

  it('needs a split the dataset has, and an open folder', async () => {
    hub.subsetFiles.mockResolvedValue(FILES);
    const input = { kind: 'dataset', id: 'roneneldan/TinyStories', splits: 'train, dev' };
    await expect(run('download_from_hub', input)).rejects.toThrow('has no split dev');
    hub.workspace = null;
    await expect(run('download_from_hub', input)).rejects.toThrow('No folder is open');
    expect(hub.downloadDataset).not.toHaveBeenCalled();
  });
});

describe('show_in_search', () => {
  it('shows one item or a search', async () => {
    hub.askApp.mockResolvedValue('shown');
    await run('show_in_search', { kind: 'papers', id: 'arXiv:2305.07759v2' });
    await run('show_in_search', { kind: 'datasets', query: 'tiny stories' });
    expect(hub.askApp.mock.calls.map(([command]) => command)).toEqual([
      { name: 'open-search', kind: 'papers', id: '2305.07759', text: '' },
      { name: 'open-search', kind: 'datasets', id: null, text: 'tiny stories' },
    ]);
    await expect(run('show_in_search', { kind: 'models', id: 'not a name' })).rejects.toThrow(
      'Not a Hugging Face repository',
    );
  });
});
