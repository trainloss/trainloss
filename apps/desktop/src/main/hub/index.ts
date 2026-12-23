import {
  arxivId,
  isArxivId,
  isRepositoryId,
  ROWS_PER_PAGE,
  type HubDatasetDetails,
  type HubModelDetails,
  type HubPage,
  type HubPaper,
  type HubPaperDetails,
  type RowsRequest,
  type TablePage,
} from '@shared/hub';
import { modelFiles, parametersOf, weightFiles } from '@shared/model-files';
import { readSecret } from '../secrets';
import { HubClient, HubError } from './client';
import { parseFiles } from './files';
import { fetchFromHub } from './net';
import {
  dtypesOf,
  papersIn,
  parseDataset,
  parseModel,
  parseModelOrigins,
  parsePaper,
  parseRows,
  parseSubsets,
  plainDescription,
} from './parse';
import { gatedProblem } from './problem';
import { checkQuery, RESULTS_PER_PAGE, searchPath } from './query';

let shared: HubClient | null = null;

/** The app's one client for the Hub, so every part of it shares kept answers and limits. */
export function hubClient(): HubClient {
  shared ??= new HubClient({
    fetch: fetchFromHub,
    token: () => readSecret('huggingface.token'),
    endpoint: process.env['HF_ENDPOINT'],
  });
  return shared;
}

/**
 * The paper with an arXiv number. The Hub has no page for some, which are still on arXiv,
 * so one it does not know keeps its number for a title.
 */
async function paperByNumber(id: string, client: HubClient): Promise<HubPaper> {
  try {
    const paper = parsePaper(await client.json(`/api/papers/${id}`));
    if (paper) return paper;
  } catch (error) {
    if (!(error instanceof HubError && error.status === 404)) throw error;
  }
  return { id, title: `arXiv ${id}`, authors: [], published: null, summary: '', upvotes: 0 };
}

/** One page of models, datasets or papers. */
export async function searchHub(
  value: unknown,
  cursor: string | null,
  client = hubClient(),
): Promise<HubPage> {
  const query = checkQuery(value);
  const number = query.kind === 'papers' ? arxivId(query.text) : null;
  if (number) return { kind: 'papers', items: [await paperByNumber(number, client)], next: null };
  const answer = await client.read(searchPath(query, cursor));
  const found: unknown = JSON.parse(answer.text);
  const items = Array.isArray(found) ? found : [];
  switch (query.kind) {
    case 'models':
      return {
        kind: 'models',
        items: items.flatMap((item) => parseModel(item) ?? []),
        next: answer.next,
      };
    case 'datasets':
      return {
        kind: 'datasets',
        items: items.flatMap((item) => parseDataset(item) ?? []),
        next: answer.next,
      };
    case 'papers': {
      // The day's papers come in numbered pages, and a search in a single one.
      const more = !query.text.trim() && items.length >= RESULTS_PER_PAGE;
      return {
        kind: 'papers',
        items: items.flatMap((item) => parsePaper(item) ?? []),
        next: more ? String(Number(cursor ?? 0) + 1) : null,
      };
    }
  }
}

function checkRepository(id: unknown): string {
  if (!isRepositoryId(id)) throw new Error(`Not a Hugging Face repository: ${String(id)}`);
  return id;
}

/** A repository's address, with each part of the name escaped. */
function repositoryPath(id: string): string {
  return id.split('/').map(encodeURIComponent).join('/');
}

export async function readModelDetails(
  id: unknown,
  client = hubClient(),
): Promise<HubModelDetails> {
  const path = repositoryPath(checkRepository(id));
  const raw = await client.json<Record<string, unknown>>(`/api/models/${path}?blobs=true`);
  const model = parseModel(raw);
  if (!model) throw new Error(`The Hugging Face Hub gave no details of ${String(id)}`);
  const files = parseFiles(raw['siblings']);
  const revision = String(raw['sha'] ?? 'main');
  let config: Record<string, unknown> | null = null;
  let locked: string | null = null;
  if (files.some((file) => file.name === 'config.json')) {
    try {
      config = await client.json(`/${repositoryPath(model.id)}/resolve/${revision}/config.json`);
    } catch (error) {
      // The rest of the page is still worth showing.
      if (error instanceof HubError && error.locked) locked = error.message;
      else if (error instanceof HubError && error.unreachable) throw error;
    }
  } else if (model.gated && !(await client.hasToken())) locked = gatedProblem(false);
  const wanted = modelFiles(files);
  const weights = weightFiles(files);
  const weightBytes = weights?.files.reduce((sum, file) => sum + file.size, 0) ?? 0;
  return {
    ...model,
    // The files themselves say more than the listing.
    weights: weights?.kind ?? null,
    parameters: model.quantized ? model.parameters : parametersOf(config, model.parameters),
    bytes: weightBytes || model.bytes,
    // The listing has the type of most models, and the configuration of all.
    type: model.type ?? (typeof config?.['model_type'] === 'string' ? config['model_type'] : null),
    ...parseModelOrigins(raw),
    revision,
    created: typeof raw['createdAt'] === 'string' ? raw['createdAt'] : null,
    dtypes: dtypesOf(raw),
    files: files.map(({ name, size }) => ({ name, size })),
    download: wanted.length
      ? { files: wanted.length, bytes: wanted.reduce((sum, file) => sum + file.size, 0) }
      : null,
    config,
    locked,
  };
}

/** What the dataset server says about a dataset, or why it has nothing to show. */
async function readSubsets(id: string, client: HubClient) {
  const address = `${client.rowsEndpoint}/size?dataset=${encodeURIComponent(id)}`;
  try {
    const raw = await client.json<Record<string, unknown>>(address);
    const subsets = parseSubsets(raw);
    const whole = (raw['size'] as { dataset?: { num_rows?: unknown } } | undefined)?.dataset;
    return {
      subsets,
      rowCount: typeof whole?.num_rows === 'number' ? whole.num_rows : null,
      partial: raw['partial'] === true,
      locked: null,
      problem: subsets.length ? null : 'The Hugging Face Hub has not prepared this dataset yet',
    };
  } catch (error) {
    if (error instanceof HubError && error.unreachable) throw error;
    const locked = error instanceof HubError && (error.status === 401 || error.status === 403);
    return {
      subsets: [],
      rowCount: null,
      partial: false,
      locked: locked ? gatedProblem(await client.hasToken()) : null,
      problem: locked ? null : 'The Hugging Face Hub cannot show the rows of this dataset',
    };
  }
}

export async function readDatasetDetails(
  id: unknown,
  client = hubClient(),
): Promise<HubDatasetDetails> {
  const path = repositoryPath(checkRepository(id));
  const fields = [
    'author',
    'cardData',
    'createdAt',
    'description',
    'downloads',
    'gated',
    'lastModified',
    'likes',
    'mainSize',
    'sha',
    'tags',
  ];
  const expand = fields.map((field) => `expand[]=${field}`).join('&');
  const raw = await client.json<Record<string, unknown>>(`/api/datasets/${path}?${expand}`);
  const dataset = parseDataset(raw);
  if (!dataset) throw new Error(`The Hugging Face Hub gave no details of ${String(id)}`);
  const tags = Array.isArray(raw['tags'])
    ? raw['tags'].filter((tag) => typeof tag === 'string')
    : [];
  return {
    ...dataset,
    revision: String(raw['sha'] ?? 'main'),
    created: typeof raw['createdAt'] === 'string' ? raw['createdAt'] : null,
    description: plainDescription(raw['description']),
    papers: papersIn(tags),
    ...(await readSubsets(dataset.id, client)),
  };
}

/** A repository's README.md without its metadata block, or null when it has none. */
export async function readCard(
  kind: unknown,
  id: unknown,
  revision: unknown,
  client = hubClient(),
): Promise<string | null> {
  const path = repositoryPath(checkRepository(id));
  if (typeof revision !== 'string' || !/^[\w.-]+$/.test(revision))
    throw new Error('Not a revision');
  const prefix = kind === 'dataset' ? '/datasets' : '';
  try {
    const { text } = await client.read(`${prefix}/${path}/resolve/${revision}/README.md`);
    return text.replace(/^\uFEFF?---\r?\n[\s\S]*?\r?\n---[ \t]*(\r?\n|$)/, '').trim() || null;
  } catch (error) {
    if (error instanceof HubError && error.status === 404) return null;
    throw error;
  }
}

export async function readPaperDetails(
  id: unknown,
  client = hubClient(),
): Promise<HubPaperDetails> {
  if (!isArxivId(id)) throw new Error(`Not an arXiv number: ${String(id)}`);
  const raw = await client
    .json<Record<string, unknown>>(`/api/papers/${id}`)
    .catch((error: unknown) => {
      if (!(error instanceof HubError && error.status === 404)) throw error;
      const message = 'Hugging Face has no page for this paper. Its PDF is on arXiv';
      throw new HubError(message, error.status, error.code, { cause: error });
    });
  const paper = parsePaper(raw);
  if (!paper) throw new Error(`The Hugging Face Hub gave no details of arXiv ${id}`);
  const all = (name: string) => (Array.isArray(raw[name]) ? (raw[name] as unknown[]) : []);
  const total = (name: string, shown: unknown[]) =>
    typeof raw[name] === 'number' ? raw[name] : shown.length;
  const models = all('linkedModels').flatMap((item) => parseModel(item) ?? []);
  const datasets = all('linkedDatasets').flatMap((item) => parseDataset(item) ?? []);
  return {
    ...paper,
    models,
    modelCount: total('numTotalModels', models),
    datasets,
    datasetCount: total('numTotalDatasets', datasets),
    code: typeof raw['githubRepo'] === 'string' ? raw['githubRepo'] : null,
  };
}

/** One page of a dataset's rows, or of those that hold a text. */
export async function readRows(value: unknown, client = hubClient()): Promise<TablePage> {
  const request = value as RowsRequest;
  checkRepository(request?.dataset);
  const named = [request.subset, request.split, request.text].every(
    (name) => typeof name === 'string' && name.length <= 300,
  );
  if (!named || !Number.isInteger(request.offset) || request.offset < 0) {
    throw new Error('Not a place in a dataset');
  }
  const params = new URLSearchParams({
    dataset: request.dataset,
    config: request.subset,
    split: request.split,
    offset: String(request.offset),
    length: String(ROWS_PER_PAGE),
  });
  const words = request.text.trim();
  if (words) params.set('query', words);
  const address = `${client.rowsEndpoint}/${words ? 'search' : 'rows'}?${params}`;
  try {
    return parseRows(await client.json(address));
  } catch (error) {
    // The dataset server answers 500 while it still builds a split's search index.
    if (words && error instanceof HubError && (error.status ?? 0) >= 500) {
      throw new HubError('The rows of this split cannot be searched', error.status, error.code, {
        cause: error,
      });
    }
    throw error;
  }
}

const MAX_PICTURE_BYTES = 12 * 1024 * 1024;

/** Whether an address is one of Hugging Face's own servers, which hold cards and rows. */
function isPictureAddress(address: string, client: HubClient): boolean {
  if (/^\/[^/]/.test(address)) return true;
  if (!URL.canParse(address)) return false;
  const { protocol, hostname } = new URL(address);
  if (client.owns(address)) return true;
  return protocol === 'https:' && /(^|\.)(huggingface\.co|hf\.co)$/.test(hostname);
}

/**
 * A picture from a dataset's row or a card, by its address or its path on the Hub. Only
 * Hugging Face's own servers are asked.
 */
export async function readPicture(value: unknown, client = hubClient()): Promise<Uint8Array> {
  const address = String(value);
  if (!isPictureAddress(address, client)) throw new Error('Not a picture on the Hugging Face Hub');
  const response = await client.open(address);
  const type = response.headers.get('Content-Type') ?? '';
  const declared = Number(response.headers.get('Content-Length') ?? 0);
  if (
    (type && !/^(image\/|application\/octet-stream|binary\/)/.test(type)) ||
    declared > MAX_PICTURE_BYTES
  ) {
    await response.body?.cancel().catch(() => undefined);
    throw new Error(declared > MAX_PICTURE_BYTES ? 'The picture is too large' : 'Not a picture');
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.byteLength > MAX_PICTURE_BYTES) throw new Error('The picture is too large');
  return bytes;
}
