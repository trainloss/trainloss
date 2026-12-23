import {
  hubQuery,
  licenseName,
  modelFit,
  ROW_CATEGORIES,
  rowCategoryName,
  taskName,
  type HubKind,
  type HubModel,
  type HubQuery,
  type HubSort,
} from '@shared/hub';

/** Which models are listed: those TrainLoss can run, those it can open, or all of them. */
export type Show = 'runs' | 'opens' | 'all';

/** What the menus over the results are set to, for one kind of result. */
export type Filters = Omit<HubQuery, 'kind' | 'text'> & { show: Show };

export function noFilters(kind: HubKind): Filters {
  const { kind: _kind, text: _text, ...filters } = hubQuery(kind);
  return { ...filters, show: 'opens' };
}

/** How many menus are set to something other than their first choice, the order aside. */
export function filterCount(filters: Filters): number {
  const { sort: _sort, show, ...others } = filters;
  return Object.values(others).filter((value) => value !== null).length + Number(show !== 'opens');
}

export interface Choice {
  value: string;
  label: string;
}

const named = (ids: readonly string[], name: (id: string) => string): Choice[] =>
  ids.map((value) => ({ value, label: name(value) }));

export const SORTS: readonly { value: HubSort; label: string }[] = [
  { value: 'downloads', label: 'Most downloads' },
  { value: 'trending', label: 'Trending' },
  { value: 'likes', label: 'Most likes' },
  { value: 'updated', label: 'Recently updated' },
];

export const SHOWS: readonly { value: Show; label: string }[] = [
  { value: 'runs', label: 'Models that run here' },
  { value: 'opens', label: 'Models that open here' },
  { value: 'all', label: 'All models' },
];

export const MODEL_TASKS = named(
  [
    'text-generation',
    'fill-mask',
    'text-classification',
    'token-classification',
    'question-answering',
    'summarization',
    'translation',
    'feature-extraction',
    'sentence-similarity',
    'image-text-to-text',
    'image-classification',
    'object-detection',
    'image-segmentation',
    'text-to-image',
    'automatic-speech-recognition',
    'text-to-speech',
    'audio-classification',
    'reinforcement-learning',
    'tabular-classification',
    'time-series-forecasting',
  ],
  taskName,
);

export const DATASET_TASKS = named(
  [
    'text-generation',
    'question-answering',
    'text-classification',
    'token-classification',
    'summarization',
    'translation',
    'fill-mask',
    'sentence-similarity',
    'text-retrieval',
    'multiple-choice',
    'table-question-answering',
    'visual-question-answering',
    'image-classification',
    'image-to-text',
    'object-detection',
    'image-segmentation',
    'text-to-image',
    'automatic-speech-recognition',
    'audio-classification',
    'reinforcement-learning',
    'tabular-classification',
    'tabular-regression',
    'time-series-forecasting',
  ],
  taskName,
);

export const LICENSES = named(
  [
    'apache-2.0',
    'mit',
    'bsd-3-clause',
    'cc0-1.0',
    'cc-by-4.0',
    'cc-by-sa-4.0',
    'cc-by-nc-4.0',
    'odc-by',
    'openrail',
    'gemma',
    'llama3.2',
    'llama3.1',
    'gpl-3.0',
    'other',
  ],
  licenseName,
);

const M = 1_000_000;

/** Ranges of parameters, named by their bounds. */
export const SIZES: readonly { value: string; label: string; range: HubQuery['parameters'] }[] = [
  { value: '-10M', label: 'Under 10M', range: [null, 10 * M] },
  { value: '10M-100M', label: '10M to 100M', range: [10 * M, 100 * M] },
  { value: '100M-500M', label: '100M to 500M', range: [100 * M, 500 * M] },
  { value: '500M-2B', label: '500M to 2B', range: [500 * M, 2000 * M] },
  { value: '2B-8B', label: '2B to 8B', range: [2000 * M, 8000 * M] },
  { value: '8B-', label: 'Over 8B', range: [8000 * M, null] },
];

export function sizeValue(range: HubQuery['parameters']): string {
  const found = SIZES.find(
    (size) => size.range?.[0] === range?.[0] && size.range?.[1] === range?.[1],
  );
  return range ? (found?.value ?? '') : '';
}

export function inRange(parameters: number | null, range: HubQuery['parameters']): boolean {
  if (!range) return true;
  if (parameters === null) return false;
  const [least, most] = range;
  return (least === null || parameters >= least) && (most === null || parameters <= most);
}

export const ROWS = named(ROW_CATEGORIES, rowCategoryName);

export const MODALITIES: readonly Choice[] = [
  { value: 'text', label: 'Text' },
  { value: 'image', label: 'Images' },
  { value: 'audio', label: 'Audio' },
  { value: 'video', label: 'Video' },
  { value: 'tabular', label: 'Tables' },
  { value: 'timeseries', label: 'Time series' },
  { value: 'document', label: 'Documents' },
  { value: '3d', label: '3D' },
];

const languageNames = new Intl.DisplayNames('en', { type: 'language', fallback: 'none' });

/** A language's English name; codes nobody named stay as they are. */
export function languageName(code: string): string {
  if (code === 'multilingual') return 'Multilingual';
  if (code === 'code') return 'Code';
  try {
    return languageNames.of(code) ?? code;
  } catch {
    return code;
  }
}

export const LANGUAGES = named(
  [
    'en',
    'ar',
    'bn',
    'zh',
    'cs',
    'nl',
    'fi',
    'fr',
    'de',
    'el',
    'he',
    'hi',
    'id',
    'it',
    'ja',
    'ko',
    'mr',
    'fa',
    'pl',
    'pt',
    'pa',
    'ro',
    'ru',
    'es',
    'sw',
    'sv',
    'ta',
    'te',
    'th',
    'tr',
    'uk',
    'ur',
    'vi',
  ],
  languageName,
);

/** Words that ask for a compressed or converted copy by name. */
const CONVERTED = /gguf|gptq|awq|onnx|mlx|exl2|bnb|quant|\b\d-?bits?\b|\bq\d/i;

/** The listed models that the Show menu lets through. */
export function shownModels(models: readonly HubModel[], show: Show, text: string): HubModel[] {
  if (show === 'all' || (show === 'opens' && CONVERTED.test(text))) return [...models];
  return models.filter((model) => {
    const fit = modelFit(model);
    return show === 'runs' ? fit === 'runs' : fit !== 'closed' && !model.quantized;
  });
}
