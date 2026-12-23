import type {
  ColumnKind,
  HubDataset,
  HubModel,
  HubPaper,
  HubSubset,
  ModelRelation,
  TableColumn,
  TablePage,
} from '@shared/hub';
import { arxivId } from '@shared/hub';

/**
 * Turns the Hub's answers into what TrainLoss shows. The Hub writes some fields as a text
 * in one repository and a list in another, and leaves out what an author did not fill in,
 * so every field is checked here and nowhere else.
 */

type Json = Record<string, unknown>;

const record = (value: unknown): Json =>
  typeof value === 'object' && value !== null && !Array.isArray(value) ? (value as Json) : {};
const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);
const text = (value: unknown): string | null =>
  typeof value === 'string' && value.trim() ? value.trim() : null;
const count = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0;
const size = (value: unknown): number | null => count(value) || null;

/** A field that holds one text, or a list of them. */
function texts(value: unknown): string[] {
  return (Array.isArray(value) ? value : [value]).flatMap((item) => text(item) ?? []);
}

function unique(values: string[]): string[] {
  return [...new Set(values)];
}

function tagsOf(raw: Json): string[] {
  return texts(raw['tags']);
}

/** The values of tags such as `license:mit`. */
function tagged(tags: string[], name: string): string[] {
  return tags.flatMap((tag) => (tag.startsWith(`${name}:`) ? tag.slice(name.length + 1) : []));
}

/** The license, by its own name when an author wrote one of theirs. */
function licenseOf(raw: Json, tags: string[]): string | null {
  const card = record(raw['cardData']);
  const [license = tagged(tags, 'license')[0] ?? null] = texts(card['license']);
  return license === 'other' ? (text(card['license_name']) ?? license) : license;
}

/** Ways of storing weights in fewer bits, which Transformers runs with another library. */
const COMPRESSED = new Set([
  'aqlm',
  'awq',
  'bitsandbytes',
  'compressed-tensors',
  'exl2',
  'gptq',
  'hqq',
]);

/** Data types that hold trained values as they are, whatever their precision. */
const isFloat = (dtype: string) => /^(BF|F)\d+/.test(dtype);

/**
 * Whether weights are stored in a compressed form. The Hub's own `quantized` relation also
 * covers models that only add an ONNX export, so the stored data types decide.
 */
function isQuantized(tags: string[], dtypes: [string, number][]): boolean {
  if (tags.some((tag) => COMPRESSED.has(tag.toLowerCase()) || /^\d+-?bit$/i.test(tag))) return true;
  const total = dtypes.reduce((sum, [, parameters]) => sum + parameters, 0);
  const whole = dtypes.reduce((sum, [type, n]) => sum + (isFloat(type) ? 0 : n), 0);
  return total > 0 && whole / total > 0.3;
}

export function dtypesOf(raw: Json): [string, number][] {
  const parameters = record(record(raw['safetensors'])['parameters']);
  return Object.entries(parameters)
    .map(([dtype, value]): [string, number] => [dtype, count(value)])
    .filter(([, value]) => value > 0)
    .sort((a, b) => b[1] - a[1]);
}

/**
 * The form a listed model's weights are in. Its tags alone do not tell: copies in other
 * formats often carry the tags of the model they were made from.
 */
function weightsOf(raw: Json, tags: string[]): HubModel['weights'] {
  if (count(record(raw['safetensors'])['total'])) return 'safetensors';
  const converted = tags.includes('gguf') || tags.includes('onnx');
  if (converted) return null;
  if (tags.includes('safetensors')) return 'safetensors';
  return tags.includes('pytorch') && record(raw['config'])['model_type'] ? 'pytorch' : null;
}

export function parseModel(value: unknown): HubModel | null {
  const raw = record(value);
  const id = text(raw['id']);
  if (!id) return null;
  const tags = tagsOf(raw);
  const stored = record(raw['safetensors']);
  return {
    id,
    task: text(raw['pipeline_tag']),
    license: licenseOf(raw, tags),
    downloads: count(raw['downloads']),
    likes: count(raw['likes']),
    updated: text(raw['lastModified']),
    gated: Boolean(raw['gated']),
    // Models listed with a paper have only the second.
    parameters: size(stored['total']) ?? size(raw['numParameters']),
    bytes: size(stored['totalFileSize']),
    type: text(record(raw['config'])['model_type']),
    weights: weightsOf(raw, tags),
    quantized: isQuantized(tags, dtypesOf(raw)),
  };
}

const RELATIONS: readonly ModelRelation[] = ['finetune', 'adapter', 'merge', 'quantized'];

/** What a model's card says about where it comes from. */
export function parseModelOrigins(value: unknown): {
  languages: string[];
  baseModels: string[];
  relation: ModelRelation | null;
  datasets: string[];
  papers: string[];
} {
  const raw = record(value);
  const card = record(raw['cardData']);
  const tags = tagsOf(raw);
  // Tags name each base model twice: alone, and with how the model came from it.
  const related = tagged(tags, 'base_model').flatMap((tag) => {
    const [relation, id] = tag.split(/:(.*)/s);
    return id && RELATIONS.includes(relation as ModelRelation)
      ? [{ relation: relation as ModelRelation, id }]
      : [];
  });
  return {
    languages: unique(texts(card['language'])),
    baseModels: unique([...texts(card['base_model']), ...related.map(({ id }) => id)]),
    relation: related[0]?.relation ?? null,
    datasets: unique([...texts(card['datasets']), ...tagged(tags, 'dataset')]),
    papers: papersIn(tags),
  };
}

export function papersIn(tags: string[]): string[] {
  return unique(tagged(tags, 'arxiv').flatMap((id) => arxivId(id) ?? []));
}

/** The Hub's size category for a number of rows. */
function rowCategory(rows: number): string | null {
  if (!rows) return null;
  const units: [limit: number, name: string][] = [
    [1e3, '1K'],
    [1e4, '10K'],
    [1e5, '100K'],
    [1e6, '1M'],
    [1e7, '10M'],
    [1e8, '100M'],
    [1e9, '1B'],
    [1e10, '10B'],
    [1e11, '100B'],
    [1e12, '1T'],
  ];
  const at = units.findIndex(([limit]) => rows < limit);
  if (at < 0) return 'n>1T';
  return at === 0 ? 'n<1K' : `${units[at - 1]![1]}<n<${units[at]![1]}`;
}

export function parseDataset(value: unknown): HubDataset | null {
  const raw = record(value);
  const id = text(raw['id']);
  if (!id) return null;
  const tags = tagsOf(raw);
  // Datasets listed with a paper have this in place of tags.
  const served = record(raw['datasetsServerInfo']);
  const either = (name: string, other: unknown) => {
    const found = tagged(tags, name);
    return found.length ? found : texts(other);
  };
  return {
    id,
    task: tagged(tags, 'task_categories')[0] ?? null,
    license: licenseOf(raw, tags),
    downloads: count(raw['downloads']),
    likes: count(raw['likes']),
    updated: text(raw['lastModified']),
    gated: Boolean(raw['gated']),
    rows: tagged(tags, 'size_categories')[0] ?? rowCategory(count(served['numRows'])),
    bytes: size(raw['mainSize']),
    formats: either('format', served['formats']),
    modalities: either('modality', served['modalities']),
    languages: unique(tagged(tags, 'language')),
  };
}

const CUT_OFF = /…?\s*See the full description on the dataset page:.*$/s;

/**
 * What a dataset is, in a few sentences. The Hub gives the start of its card as plain text,
 * where headings are short lines without a full stop.
 */
export function plainDescription(value: unknown): string {
  const whole = text(value) ?? '';
  const cut = CUT_OFF.test(whole);
  const lines = whole
    .replace(CUT_OFF, '')
    .split('\n')
    .map((line) => line.replace(/\s+/g, ' ').trim())
    .filter(Boolean);
  // The last line of a cut text is most likely a sentence that lost its end.
  const sentences = lines.filter(
    (line, index) =>
      line.length > 80 || /[.!?:;,]$/.test(line) || (cut && index === lines.length - 1),
  );
  const summary = (sentences.length ? sentences : lines).join(' ');
  return cut && summary && !/[.!?]$/.test(summary) ? `${summary}…` : summary;
}

/** Titles and abstracts come with the line breaks of the paper's listing. */
const oneLine = (value: unknown) => (text(value) ?? '').replace(/\s+/g, ' ');

export function parsePaper(value: unknown): HubPaper | null {
  const outer = record(value);
  const raw = 'paper' in outer ? record(outer['paper']) : outer;
  const id = arxivId(text(raw['id']) ?? '');
  if (!id) return null;
  return {
    id,
    title: oneLine(raw['title']) || `arXiv ${id}`,
    authors: list(raw['authors']).flatMap((author) => text(record(author)['name']) ?? []),
    published: text(raw['publishedAt']),
    // Blank lines part paragraphs; single ones only wrap the text.
    summary: (text(raw['summary']) ?? '')
      .split(/\n\s*\n/)
      .map(oneLine)
      .filter(Boolean)
      .join('\n\n'),
    upvotes: count(raw['upvotes']),
  };
}

/** The subsets and splits of a dataset with their sizes, from the dataset server. */
export function parseSubsets(value: unknown): HubSubset[] {
  const subsets = new Map<string, HubSubset>();
  for (const entry of list(record(record(value)['size'])['splits']).map(record)) {
    const name = text(entry['config']);
    const split = text(entry['split']);
    if (!name || !split) continue;
    const subset = subsets.get(name) ?? { name, splits: [] };
    subset.splits.push({
      name: split,
      rows: count(entry['num_rows']),
      bytes: count(entry['num_bytes_parquet_files']),
    });
    subsets.set(name, subset);
  }
  const rank = (split: string) => ['train', 'validation', 'test'].indexOf(split) + 1 || 9;
  for (const subset of subsets.values()) {
    subset.splits.sort((a, b) => rank(a.name) - rank(b.name) || a.name.localeCompare(b.name));
  }
  return [...subsets.values()];
}

const NUMBERS = /^(u?int|float|decimal)\d*/;

/** A column's kind and type, from the features the dataset server lists. */
export function parseColumn(value: unknown): TableColumn {
  const raw = record(value);
  const name = String(raw['name'] ?? '');
  const feature = raw['type'];
  const made = text(record(feature)['_type']);
  if (made === 'Value') {
    const type = text(record(feature)['dtype']) ?? 'value';
    const kind: ColumnKind = NUMBERS.test(type)
      ? 'number'
      : type === 'bool'
        ? 'boolean'
        : /string|^date|^time|^duration/.test(type)
          ? 'text'
          : 'data';
    return { name, kind, type };
  }
  if (made === 'ClassLabel') {
    return { name, kind: 'label', type: 'label', labels: texts(record(feature)['names']) };
  }
  if (made === 'Image') return { name, kind: 'image', type: 'image' };
  if (made === 'Audio') return { name, kind: 'audio', type: 'audio' };
  return { name, kind: 'data', type: Array.isArray(feature) || made ? 'list' : 'struct' };
}

export function parseRows(value: unknown): TablePage {
  const raw = record(value);
  const columns = list(raw['features']).map(parseColumn);
  const names = columns.map((column) => column.name);
  return {
    columns,
    rows: list(raw['rows']).map((item) => {
      const entry = record(item);
      const cells = record(entry['row']);
      return {
        index: count(entry['row_idx']),
        cells: names.map((name) => cells[name] ?? null),
        cut: texts(entry['truncated_cells'])
          .map((name) => names.indexOf(name))
          .filter((at) => at >= 0),
      };
    }),
    total: typeof raw['num_rows_total'] === 'number' ? raw['num_rows_total'] : null,
  };
}
