import { isRecognizedModelType } from '@trainloss/models';
import type { ModelFile } from './models';

/** Types and rules for searching the Hugging Face Hub, shared by both processes. */

export type HubKind = 'models' | 'datasets' | 'papers';

export const HUB_KINDS: readonly HubKind[] = ['models', 'datasets', 'papers'];

/** The orders the Hub can list repositories in. */
export type HubSort = 'downloads' | 'trending' | 'likes' | 'updated';

export const HUB_SORTS: readonly HubSort[] = ['downloads', 'trending', 'likes', 'updated'];

/** What to look for. Filters that do not apply to `kind` are ignored. */
export interface HubQuery {
  kind: HubKind;
  text: string;
  sort: HubSort;
  /** A model's task or a dataset's task category, such as `text-generation`. */
  task: string | null;
  /** A license id, such as `apache-2.0`. */
  license: string | null;
  /** Datasets: a language code, such as `en`. */
  language: string | null;
  /** Models: the least and the most parameters; null where there is no bound. */
  parameters: [least: number | null, most: number | null] | null;
  /** Datasets: one of the Hub's size categories, such as `1M<n<10M`. */
  rows: string | null;
  /** Datasets: what the rows hold, such as `text` or `image`. */
  modality: string | null;
  /**
   * Only repositories connected to one paper, model or dataset, as the Hub tags them:
   * `arxiv:2305.07759`, `base_model:owner/name` or `dataset:owner/name`.
   */
  related: string | null;
}

export function hubQuery(kind: HubKind, changes: Partial<Omit<HubQuery, 'kind'>> = {}): HubQuery {
  return {
    kind,
    text: '',
    sort: 'downloads',
    task: null,
    license: null,
    language: null,
    parameters: null,
    rows: null,
    modality: null,
    related: null,
    ...changes,
  };
}

interface HubRepository {
  /** `owner/name`, or a bare name for a few of the oldest repositories. */
  id: string;
  task: string | null;
  license: string | null;
  /** Downloads in the last 30 days. */
  downloads: number;
  likes: number;
  updated: string | null;
  /** Its files need an account whose owner accepted the repository's terms. */
  gated: boolean;
}

export interface HubModel extends HubRepository {
  parameters: number | null;
  /** Size of the safetensors weights in bytes. */
  bytes: number | null;
  /** The `model_type` in its config.json. */
  type: string | null;
  /** The form its weights are in, or null when there are none TrainLoss reads. */
  weights: 'safetensors' | 'pytorch' | null;
  /** Its weights are stored in a compressed form that needs another library to run. */
  quantized: boolean;
}

/**
 * What TrainLoss can do with a model: run text through it, only draw it and its weights,
 * or nothing.
 */
export type ModelFit = 'runs' | 'opens' | 'closed';

export function modelFit(model: Pick<HubModel, 'type' | 'weights' | 'quantized'>): ModelFit {
  if (!model.weights) return 'closed';
  if (model.type && isRecognizedModelType(model.type)) return model.quantized ? 'opens' : 'runs';
  // Without safetensors the drawing has only the configuration to go by.
  return model.weights === 'safetensors' || model.type ? 'opens' : 'closed';
}

export interface HubDataset extends HubRepository {
  /** The Hub's size category, such as `1M<n<10M`. */
  rows: string | null;
  bytes: number | null;
  formats: string[];
  modalities: string[];
  languages: string[];
}

export interface HubPaper {
  /** The arXiv number, such as `2305.07759`. */
  id: string;
  title: string;
  authors: string[];
  published: string | null;
  summary: string;
  upvotes: number;
}

/** One page of results, and where the next one starts. */
export type HubPage =
  | { kind: 'models'; items: HubModel[]; next: string | null }
  | { kind: 'datasets'; items: HubDataset[]; next: string | null }
  | { kind: 'papers'; items: HubPaper[]; next: string | null };

/** How a model came from another one. */
export type ModelRelation = 'finetune' | 'adapter' | 'merge' | 'quantized';

export interface HubModelDetails extends HubModel {
  /** The commit everything here was read from. */
  revision: string;
  created: string | null;
  languages: string[];
  baseModels: string[];
  relation: ModelRelation | null;
  /** Datasets its card names as training data. */
  datasets: string[];
  /** arXiv numbers of the papers its card cites. */
  papers: string[];
  /** Parameters stored in each data type. */
  dtypes: [dtype: string, parameters: number][];
  files: ModelFile[];
  /** What a download fetches, or null when TrainLoss could not use it. */
  download: { files: number; bytes: number } | null;
  /** Its config.json, when there is one that can be read. */
  config: Record<string, unknown> | null;
  /** Why its files cannot be read with the access TrainLoss has, or null when they can. */
  locked: string | null;
}

export interface HubSplit {
  name: string;
  rows: number;
  /** Size of its Parquet files in bytes. */
  bytes: number;
}

/** A part of a dataset with its own columns, which the Hub calls a subset or config. */
export interface HubSubset {
  name: string;
  splits: HubSplit[];
}

export interface HubDatasetDetails extends HubDataset {
  revision: string;
  created: string | null;
  description: string;
  papers: string[];
  subsets: HubSubset[];
  /** Rows in all subsets, or null when the Hub has not counted them. */
  rowCount: number | null;
  /** True when the Hub converted only the first few gigabytes to Parquet. */
  partial: boolean;
  /** Why its rows cannot be read with the access TrainLoss has, or null when they can. */
  locked: string | null;
  /** Any other reason its rows cannot be shown. */
  problem: string | null;
}

export interface HubPaperDetails extends HubPaper {
  /** Repositories that cite the paper, most used first, and how many there are. */
  models: HubModel[];
  modelCount: number;
  datasets: HubDataset[];
  datasetCount: number;
  code: string | null;
}

/** What a column of a dataset holds, which decides how its cells are drawn. */
export type ColumnKind = 'text' | 'number' | 'boolean' | 'label' | 'image' | 'audio' | 'data';

export interface TableColumn {
  name: string;
  kind: ColumnKind;
  /** The type as its source writes it, such as `string` or `int64`. */
  type: string;
  /** The names of a label column's classes, in order of their numbers. */
  labels?: string[];
}

export interface TableRow {
  /** Its place in the split, from 0. */
  index: number;
  /** One value per column. An image is `{ src, width, height }`. */
  cells: unknown[];
  /** Columns whose value was too long to send whole. */
  cut: number[];
}

export interface TablePage {
  columns: TableColumn[];
  rows: TableRow[];
  /** Rows there are in all, or null when nobody counted them. */
  total: number | null;
  /** How many rows were searched, when a search of a large file stopped before its end. */
  searched?: number | null;
}

export interface RowsRequest {
  dataset: string;
  subset: string;
  split: string;
  offset: number;
  /** Only rows with this text. */
  text: string;
}

/** Rows in one page of a dataset, the most the Hub gives at once. */
export const ROWS_PER_PAGE = 100;

/** A picture in a dataset's row. */
export interface PictureCell {
  src: string;
  width: number;
  height: number;
}

export function isPictureCell(value: unknown): value is PictureCell {
  return (
    typeof value === 'object' && value !== null && typeof (value as PictureCell).src === 'string'
  );
}

/**
 * Why the Hub did not answer, which decides what the page offers to do about it. `locked` is
 * what a Hugging Face token may open.
 */
export interface HubFailure {
  kind: 'offline' | 'locked' | 'missing' | 'busy' | 'other';
  message: string;
}

export type HubResult<T> = { ok: true; value: T } | { ok: false; failure: HubFailure };

/** What a Hub address or a typed name points to. */
export type HubTarget = { kind: HubKind; id: string };

const NAME = String.raw`[A-Za-z0-9][\w.-]*`;
const REPOSITORY = new RegExp(`^${NAME}(?:/${NAME})?$`);
const ARXIV = /^(\d{4}\.\d{4,5})(?:v\d+)?$/;

/** Whether a name can be a repository's: `owner/name`, or one of the old bare names. */
export function isRepositoryId(id: unknown): id is string {
  return typeof id === 'string' && id.length <= 200 && REPOSITORY.test(id) && !id.includes('..');
}

export function isArxivId(id: unknown): id is string {
  return typeof id === 'string' && ARXIV.test(id);
}

/** The arXiv number without its version, or null. */
export function arxivId(text: string): string | null {
  return ARXIV.exec(text.trim().replace(/^arxiv:\s*/i, ''))?.[1] ?? null;
}

/** Pages of huggingface.co that are not repositories, though they look like `owner/name`. */
const SITE_PAGES = new Set([
  'api',
  'blog',
  'chat',
  'collections',
  'docs',
  'enterprise',
  'join',
  'learn',
  'login',
  'models',
  'new',
  'organizations',
  'posts',
  'pricing',
  'settings',
  'spaces',
  'tasks',
  'terms-of-service',
]);

/**
 * What an address on huggingface.co or arxiv.org points to, or null for any other address.
 * People paste these from papers, cards and chats.
 */
export function hubTarget(address: string): HubTarget | null {
  let url: URL;
  try {
    url = new URL(/^[a-z]+:\/\//i.test(address) ? address : `https://${address}`);
  } catch {
    return null;
  }
  const host = url.hostname.replace(/^www\./, '');
  const parts = url.pathname.split('/').filter(Boolean);
  if (host === 'arxiv.org' && ['abs', 'pdf', 'html'].includes(parts[0] ?? '')) {
    const id = arxivId((parts[1] ?? '').replace(/\.pdf$/, ''));
    return id ? { kind: 'papers', id } : null;
  }
  if (host !== 'huggingface.co' && host !== 'hf.co') return null;
  const [first = '', second, third] = parts;
  if (first === 'papers') {
    const id = arxivId(second ?? '');
    return id ? { kind: 'papers', id } : null;
  }
  if (first === 'datasets') {
    // datasets/owner/name, or datasets/name for the oldest ones.
    const id =
      third && !['blob', 'tree', 'resolve', 'viewer'].includes(third)
        ? `${second}/${third}`
        : second;
    return isRepositoryId(id) ? { kind: 'datasets', id } : null;
  }
  if (!first || SITE_PAGES.has(first)) return null;
  const id = second && !['blob', 'tree', 'resolve'].includes(second) ? `${first}/${second}` : first;
  return isRepositoryId(id) && id.includes('/') ? { kind: 'models', id } : null;
}

/**
 * What text in the search field means: an address or an arXiv number names one thing, and
 * anything else is looked for in the kind being searched.
 */
export function readSearch(text: string, kind: HubKind): HubTarget | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const paper = arxivId(trimmed);
  if (paper) return { kind: 'papers', id: paper };
  if (/^(https?:\/\/|(www\.)?(huggingface\.co|hf\.co|arxiv\.org)\/)/i.test(trimmed)) {
    return hubTarget(trimmed);
  }
  if (kind === 'papers') return null;
  const id = trimmed.replace(/^hf:/, '');
  return id.includes('/') && isRepositoryId(id) ? { kind, id } : null;
}

/** Letters and digits only, in lower case, so "tiny stories" finds TinyStories. */
export function plainText(text: string): string {
  return text
    .normalize('NFKD')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, '');
}

/** What a name scores when it is just what was searched for, whatever its spelling. */
export const EXACT_MATCH = 20;

/**
 * How well a name answers a search, or 0 when it does not. Every word has to be in the
 * name or in `also`, which counts for less. The last part of a path or of `owner/name`
 * counts as a name of its own.
 */
export function matchScore(search: string, name: string, also = ''): number {
  const words = search
    .toLowerCase()
    .split(/[\s/]+/)
    .map(plainText)
    .filter(Boolean);
  if (!words.length) return 1;
  const around = plainText(also);
  const last = name.split('/').pop() ?? name;
  return Math.max(
    scoreName(words, plainText(name), around),
    last === name ? 0 : scoreName(words, plainText(last), around + plainText(name)),
  );
}

function scoreName(words: readonly string[], plain: string, around: string): number {
  let score = 0;
  for (const word of words) {
    const at = plain.indexOf(word);
    if (at === 0) score += 4;
    else if (at > 0) score += 3;
    else if (around.includes(word)) score += 1;
    else return 0;
  }
  score /= words.length;
  const whole = words.join('');
  if (plain === whole) return score + EXACT_MATCH;
  if (plain.startsWith(whole)) return score + 6;
  return plain.includes(whole) ? score + 3 : score;
}

const LICENSES: Record<string, string> = {
  'afl-3.0': 'AFL 3.0',
  'agpl-3.0': 'AGPL 3.0',
  'apache-2.0': 'Apache 2.0',
  'artistic-2.0': 'Artistic 2.0',
  'bigscience-bloom-rail-1.0': 'BLOOM RAIL 1.0',
  'bigscience-openrail-m': 'OpenRAIL-M',
  'bsd-2-clause': 'BSD 2-Clause',
  'bsd-3-clause': 'BSD 3-Clause',
  'bsl-1.0': 'BSL 1.0',
  cc: 'Creative Commons',
  'cc0-1.0': 'CC0 1.0',
  'cdla-permissive-2.0': 'CDLA Permissive 2.0',
  'cdla-sharing-1.0': 'CDLA Sharing 1.0',
  'deepfloyd-if-license': 'DeepFloyd IF',
  gemma: 'Gemma',
  'gpl-3.0': 'GPL 3.0',
  gfdl: 'GFDL',
  'lgpl-3.0': 'LGPL 3.0',
  mit: 'MIT',
  'mpl-2.0': 'MPL 2.0',
  odbl: 'ODbL',
  'odc-by': 'ODC-BY',
  openrail: 'OpenRAIL',
  other: 'Other',
  pddl: 'PDDL',
  unknown: 'Unknown',
  unlicense: 'Unlicense',
  wtfpl: 'WTFPL',
};

/** A license's name as people write it: `cc-by-sa-4.0` is CC BY-SA 4.0. */
export function licenseName(id: string): string {
  const known = LICENSES[id];
  if (known) return known;
  const commons = /^cc-(by(?:-nc)?(?:-(?:sa|nd))?)(?:-(\d\.\d))?$/.exec(id);
  if (commons) return `CC ${commons[1]!.toUpperCase()}${commons[2] ? ` ${commons[2]}` : ''}`;
  const llama = /^llama(\d(?:\.\d)?)$/.exec(id);
  if (llama) return `Llama ${llama[1]}`;
  return id;
}

const TASKS: Record<string, string> = {
  'any-to-any': 'Any to any',
  'audio-text-to-text': 'Audio and text to text',
  'automatic-speech-recognition': 'Speech recognition',
  'feature-extraction': 'Embeddings',
  'fill-mask': 'Fill in the mask',
  'image-text-to-text': 'Image and text to text',
  'text-to-speech': 'Speech synthesis',
  'zero-shot-classification': 'Zero-shot classification',
  'zero-shot-image-classification': 'Zero-shot image classification',
};

/** A task's name in words: `text-generation` is Text generation. */
export function taskName(id: string): string {
  const known = TASKS[id];
  if (known) return known;
  const words = id.replace(/[-_]+/g, ' ').trim();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

const ROW_COUNTS: Record<string, string> = {
  'n<1K': 'Under 1K',
  '1K<n<10K': '1K to 10K',
  '10K<n<100K': '10K to 100K',
  '100K<n<1M': '100K to 1M',
  '1M<n<10M': '1M to 10M',
  '10M<n<100M': '10M to 100M',
  '100M<n<1B': '100M to 1B',
  '1B<n<10B': '1B to 10B',
  '10B<n<100B': '10B to 100B',
  '100B<n<1T': '100B to 1T',
  'n>1T': 'Over 1T',
};

export const ROW_CATEGORIES: readonly string[] = Object.keys(ROW_COUNTS);

/** A size category in words: `1M<n<10M` is 1M to 10M. */
export function rowCategoryName(id: string): string {
  return ROW_COUNTS[id] ?? id;
}

/** What a downloaded file's name ends with until the rest of its download is there too. */
export const WAITING_SUFFIX = '.trainloss';
/** What it ends with while it is still arriving. */
export const ARRIVING_SUFFIX = `${WAITING_SUFFIX}.incomplete`;

/** Whether a file belongs to a download that is not finished. */
export function isUnfinishedFile(name: string): boolean {
  return name.endsWith(WAITING_SUFFIX) || name.endsWith(ARRIVING_SUFFIX);
}

/** How a download stands. */
export type DownloadState = 'waiting' | 'running' | 'done' | 'failed';

export interface Download {
  /** `model:owner/name`, or `dataset:owner/name:subset`. */
  id: string;
  kind: 'model' | 'dataset';
  repository: string;
  /** What is shown: the repository's name, with the subset of a dataset that has several. */
  title: string;
  state: DownloadState;
  bytes: number;
  received: number;
  /** Bytes per second over the last seconds, while it runs. */
  rate: number;
  error: string | null;
  /** Where the files are, once they are all there. */
  path: string | null;
}

export function modelDownloadId(repository: string): string {
  return `model:${repository}`;
}

export function datasetDownloadId(repository: string, subset: string): string {
  return `dataset:${repository}:${subset}`;
}

/** Which part of a dataset to download, and where to. */
export interface DatasetDownloadRequest {
  dataset: string;
  subset: string;
  /** Each split wanted, with how many of its files; null for all of them. */
  splits: { name: string; files: number | null }[];
  /** `project` is the data folder of the open folder; `choose` asks in a dialog. */
  place: 'project' | 'choose';
}

/** The Parquet files of a subset, which a download takes whole. */
export interface SubsetFiles {
  splits: { name: string; files: number[] }[];
}

/** How many of a split's files, from the first, fit in `bytes`. At least one is taken. */
export function filesWithin(sizes: readonly number[], bytes: number): number {
  let files = 0;
  let total = 0;
  for (const size of sizes) {
    total += size;
    if (total > bytes && files) break;
    files += 1;
  }
  return files;
}

/** How much of a split a download took. */
export interface DownloadedSplit {
  name: string;
  files: number;
  of: number;
}

/** A dataset downloaded from the Hub. */
export interface DownloadedDataset {
  repository: string;
  subset: string;
  path: string;
  splits: DownloadedSplit[];
}

/** A model on this computer. */
export interface LocalModel {
  /** What opens it: its name on the Hub when it was downloaded from there, or its folder. */
  source: string;
  path: string;
  name: string;
  /** Whether it is in the open folder, in the Hugging Face cache or was opened from elsewhere. */
  place: 'project' | 'cache' | 'recent';
  /** The Hub repository it was downloaded from, when that is known. */
  repository: string | null;
  /** The `model_type` in its config.json. */
  type: string | null;
  parameters: number | null;
  bytes: number;
}

/** A dataset on this computer. */
export interface LocalDataset {
  path: string;
  name: string;
  place: 'project' | 'downloaded' | 'recent';
  repository: string | null;
  files: number;
  bytes: number;
}
