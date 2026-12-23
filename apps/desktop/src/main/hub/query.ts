import type { HubKind, HubQuery, HubSort } from '@shared/hub';
import { HUB_KINDS, HUB_SORTS } from '@shared/hub';

/** Repositories in one page of results. */
export const RESULTS_PER_PAGE = 30;

const SORTS: Record<HubSort, string> = {
  downloads: 'downloads',
  trending: 'trendingScore',
  likes: 'likes',
  updated: 'lastModified',
};

/** The fields each list shows. Asking for them by name keeps the answers small. */
const MODEL_FIELDS = [
  'config',
  'downloads',
  'gated',
  'lastModified',
  'likes',
  'pipeline_tag',
  'safetensors',
  'tags',
];
const DATASET_FIELDS = ['downloads', 'gated', 'lastModified', 'likes', 'mainSize', 'tags'];

/** The address of a page of results on the Hub, from `cursor` on. */
export function searchPath(query: HubQuery, cursor: string | null): string {
  const params = new URLSearchParams();
  const words = query.text.trim();
  if (query.kind === 'papers') {
    if (words) {
      params.set('q', words);
      params.set('limit', '60');
      return `/api/papers/search?${params}`;
    }
    params.set('sort', 'trending');
    params.set('limit', String(RESULTS_PER_PAGE));
    params.set('p', cursor ?? '0');
    return `/api/daily_papers?${params}`;
  }

  if (words) params.set('search', words);
  const filters: string[] = [];
  if (query.kind === 'models') {
    if (query.task) params.set('pipeline_tag', query.task);
    if (query.parameters) {
      const [least, most] = query.parameters;
      const bounds = [
        ...(least === null ? [] : [`min:${least}`]),
        ...(most === null ? [] : [`max:${most}`]),
      ];
      if (bounds.length) params.set('num_parameters', bounds.join(','));
    }
  } else {
    if (query.task) filters.push(`task_categories:${query.task}`);
    if (query.language) filters.push(`language:${query.language}`);
    if (query.rows) filters.push(`size_categories:${query.rows}`);
    if (query.modality) filters.push(`modality:${query.modality}`);
  }
  if (query.license) filters.push(`license:${query.license}`);
  if (query.related) filters.push(query.related);
  if (filters.length) params.set('filter', filters.join(','));
  params.set('sort', SORTS[query.sort]);
  params.set('direction', '-1');
  params.set('limit', String(RESULTS_PER_PAGE));
  for (const field of query.kind === 'models' ? MODEL_FIELDS : DATASET_FIELDS) {
    params.append('expand[]', field);
  }
  if (cursor) params.set('cursor', cursor);
  return `/api/${query.kind}?${params}`;
}

const isWord = (value: unknown) =>
  value === null || (typeof value === 'string' && /^[\w<>.:+-]{1,64}$/.test(value));

const isRelated = (value: unknown) =>
  value === null ||
  (typeof value === 'string' && /^(arxiv|base_model|dataset):[\w./-]{1,200}$/.test(value));

const isBound = (value: unknown) =>
  value === null || (typeof value === 'number' && Number.isInteger(value) && value >= 0);

/** Checks a query sent from the window. */
export function checkQuery(value: unknown): HubQuery {
  const query = value as HubQuery;
  const { parameters } = query ?? {};
  const valid =
    typeof query === 'object' &&
    query !== null &&
    HUB_KINDS.includes(query.kind as HubKind) &&
    HUB_SORTS.includes(query.sort as HubSort) &&
    typeof query.text === 'string' &&
    query.text.length <= 300 &&
    [query.task, query.license, query.language, query.rows, query.modality].every(isWord) &&
    isRelated(query.related) &&
    (parameters === null ||
      (Array.isArray(parameters) && parameters.length === 2 && parameters.every(isBound)));
  if (!valid) throw new Error('Not a search');
  return query;
}
