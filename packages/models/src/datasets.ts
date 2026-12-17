/**
 * Pretraining datasets with their documented composition. Every figure comes from the
 * source named in the entry and is stored in the unit that source uses; nothing is
 * converted or estimated. Totals are the source's own where it states one.
 */

export type DatasetUnit = 'tokens' | 'GiB' | 'GB' | 'documents';

export interface DatasetComponent {
  name: string;
  /** Size in the dataset's unit. */
  size: number;
  /** Share of the training mixture, 0 to 1, where the source gives one. */
  weight?: number;
  /**
   * Passes over the component in one pass over the dataset, or the sampling proportion
   * the source lists, where it gives one.
   */
  epochs?: number;
  documents?: number;
}

export interface DocumentedDataset {
  /** Hugging Face Hub repository. */
  id: string;
  name: string;
  year: number;
  license: string;
  unit: DatasetUnit;
  /** What the sizes count, in the source's terms. */
  measure: string;
  total: number;
  components: DatasetComponent[];
  source: { label: string; url: string };
  /** Column title for `epochs`, which sources name differently. */
  epochsLabel?: string;
}

const B = 1e9;
const T = 1e12;

export const DOCUMENTED_DATASETS: DocumentedDataset[] = [
  {
    id: 'EleutherAI/pile',
    name: 'The Pile',
    year: 2020,
    license: 'Per component',
    unit: 'GiB',
    measure: 'Raw size before up- or down-sampling',
    total: 825.18,
    epochsLabel: 'Epochs',
    components: [
      { name: 'Pile-CC', size: 227.12, weight: 0.1811, epochs: 1 },
      { name: 'PubMed Central', size: 90.27, weight: 0.144, epochs: 2 },
      { name: 'Books3', size: 100.96, weight: 0.1207, epochs: 1.5 },
      { name: 'OpenWebText2', size: 62.77, weight: 0.1001, epochs: 2 },
      { name: 'ArXiv', size: 56.21, weight: 0.0896, epochs: 2 },
      { name: 'Github', size: 95.16, weight: 0.0759, epochs: 1 },
      { name: 'FreeLaw', size: 51.15, weight: 0.0612, epochs: 1.5 },
      { name: 'Stack Exchange', size: 32.2, weight: 0.0513, epochs: 2 },
      { name: 'USPTO Backgrounds', size: 22.9, weight: 0.0365, epochs: 2 },
      { name: 'PubMed Abstracts', size: 19.26, weight: 0.0307, epochs: 2 },
      { name: 'Gutenberg (PG-19)', size: 10.88, weight: 0.0217, epochs: 2.5 },
      { name: 'OpenSubtitles', size: 12.98, weight: 0.0155, epochs: 1.5 },
      { name: 'Wikipedia (en)', size: 6.38, weight: 0.0153, epochs: 3 },
      { name: 'DM Mathematics', size: 7.75, weight: 0.0124, epochs: 2 },
      { name: 'Ubuntu IRC', size: 5.52, weight: 0.0088, epochs: 2 },
      { name: 'BookCorpus2', size: 6.3, weight: 0.0075, epochs: 1.5 },
      { name: 'EuroParl', size: 4.59, weight: 0.0073, epochs: 2 },
      { name: 'HackerNews', size: 3.9, weight: 0.0062, epochs: 2 },
      { name: 'YoutubeSubtitles', size: 3.73, weight: 0.006, epochs: 2 },
      { name: 'PhilPapers', size: 2.38, weight: 0.0038, epochs: 2 },
      { name: 'NIH ExPorter', size: 1.89, weight: 0.003, epochs: 2 },
      { name: 'Enron Emails', size: 0.88, weight: 0.0014, epochs: 2 },
    ],
    source: {
      label: 'The Pile, table 1 (arXiv 2101.00027)',
      url: 'https://arxiv.org/abs/2101.00027',
    },
  },
  {
    id: 'togethercomputer/RedPajama-Data-1T',
    name: 'RedPajama-Data-1T',
    year: 2023,
    license: 'Per component',
    unit: 'tokens',
    measure: 'Tokens',
    total: 1.2 * T,
    components: [
      { name: 'Common Crawl', size: 878 * B },
      { name: 'C4', size: 175 * B },
      { name: 'GitHub', size: 59 * B },
      { name: 'ArXiv', size: 28 * B },
      { name: 'Wikipedia', size: 24 * B },
      { name: 'StackExchange', size: 20 * B },
    ],
    source: {
      label: 'Dataset card',
      url: 'https://huggingface.co/datasets/togethercomputer/RedPajama-Data-1T',
    },
  },
  {
    id: 'allenai/dolma',
    name: 'Dolma v1.7',
    year: 2024,
    license: 'ODC-BY',
    unit: 'tokens',
    measure: 'OLMo tokens',
    total: 2308.5 * B,
    epochsLabel: 'Sampled',
    components: [
      { name: "Dolma's CC", size: 1195.5 * B, documents: 875.2e6, epochs: 0.5 },
      { name: 'Refined Web', size: 456.4 * B, documents: 664.0e6, epochs: 1 },
      { name: 'StarCoder', size: 263.8 * B, documents: 206.6e6, epochs: 1 },
      { name: 'C4', size: 138.4 * B, documents: 249.9e6, epochs: 0.5 },
      { name: 'Reddit', size: 79.9 * B, documents: 377.4e6, epochs: 1 },
      { name: 'Semantic Scholar', size: 57.2 * B, documents: 38.8e6, epochs: 1 },
      { name: 'arXiv', size: 28.0 * B, documents: 1.5e6, epochs: 1 },
      { name: 'StackExchange', size: 19.6 * B, documents: 29.3e6, epochs: 1 },
      { name: 'Flan', size: 16.5 * B, documents: 52.1e6, epochs: 1 },
      { name: 'CC News', size: 14.3 * B, documents: 22.0e6, epochs: 1 },
      { name: 'OpenWebMath', size: 12.6 * B, documents: 2.9e6, epochs: 1 },
      { name: 'Algebraic Stack', size: 12.6 * B, documents: 2.8e6, epochs: 1 },
      { name: 'Project Gutenberg', size: 5.3 * B, documents: 0.0556e6, epochs: 1 },
      { name: 'MegaWika', size: 4.6 * B, documents: 3.2e6, epochs: 1 },
      { name: 'Wikipedia & Wikibooks', size: 3.7 * B, documents: 6.2e6, epochs: 2 },
    ],
    source: { label: 'Dataset card', url: 'https://huggingface.co/datasets/allenai/dolma' },
  },
  {
    id: 'allenai/olmo-mix-1124',
    name: 'OLMo 2 mix (1124)',
    year: 2024,
    license: 'ODC-BY',
    unit: 'tokens',
    measure: 'Tokens',
    total: 3.9 * T,
    components: [
      { name: 'DCLM-Baseline', size: 3.7 * T, documents: 2.95e9 },
      { name: 'StarCoder', size: 83.0 * B, documents: 78.7e6 },
      { name: 'peS2o', size: 58.6 * B, documents: 38e6 },
      { name: 'arXiv', size: 20.8 * B, documents: 3.95e6 },
      { name: 'OpenWebMath', size: 12.2 * B, documents: 2.89e6 },
      { name: 'Algebraic Stack', size: 11.8 * B, documents: 2.83e6 },
      { name: 'Wikipedia', size: 3.66 * B, documents: 6.17e6 },
    ],
    source: {
      label: 'Dataset card',
      url: 'https://huggingface.co/datasets/allenai/olmo-mix-1124',
    },
  },
  {
    id: 'HuggingFaceTB/smollm-corpus',
    name: 'SmolLM-Corpus',
    year: 2024,
    license: 'ODC-BY',
    unit: 'tokens',
    measure: 'Tokens',
    total: 252 * B,
    components: [
      { name: 'FineWeb-Edu (deduplicated)', size: 220 * B },
      { name: 'Cosmopedia v2', size: 28 * B, documents: 39e6 },
      { name: 'Python-Edu', size: 4 * B },
    ],
    source: { label: 'SmolLM blog post', url: 'https://huggingface.co/blog/smollm' },
  },
  {
    id: 'HuggingFaceFW/fineweb',
    name: 'FineWeb',
    year: 2024,
    license: 'ODC-BY',
    unit: 'tokens',
    measure: 'Tokens',
    total: 18.5 * T,
    components: [{ name: 'Common Crawl, 96 dumps from 2013 to April 2024', size: 18.5 * T }],
    source: {
      label: 'Dataset card',
      url: 'https://huggingface.co/datasets/HuggingFaceFW/fineweb',
    },
  },
  {
    id: 'HuggingFaceFW/fineweb-edu',
    name: 'FineWeb-Edu',
    year: 2024,
    license: 'ODC-BY',
    unit: 'tokens',
    measure: 'Tokens',
    total: 1.3 * T,
    components: [{ name: 'FineWeb pages rated educational', size: 1.3 * T }],
    source: {
      label: 'Dataset card',
      url: 'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu',
    },
  },
  {
    id: 'allenai/c4',
    name: 'C4 (en)',
    year: 2019,
    license: 'ODC-BY',
    unit: 'GB',
    measure: 'Size of the en variant',
    total: 305,
    components: [{ name: 'Common Crawl', size: 305 }],
    source: { label: 'Dataset card', url: 'https://huggingface.co/datasets/allenai/c4' },
  },
  {
    id: 'Skylion007/openwebtext',
    name: 'OpenWebText',
    year: 2019,
    license: 'CC0-1.0',
    unit: 'documents',
    measure: 'Documents',
    total: 8_013_769,
    components: [{ name: 'Web pages linked from Reddit', size: 8_013_769 }],
    source: {
      label: 'Dataset card',
      url: 'https://huggingface.co/datasets/Skylion007/openwebtext',
    },
  },
];

const COMPACT = [
  { value: T, suffix: 'T' },
  { value: B, suffix: 'B' },
  { value: 1e6, suffix: 'M' },
  { value: 1e3, suffix: 'K' },
];

function compact(value: number): string {
  const step = COMPACT.find((entry) => value >= entry.value);
  if (!step) return String(value);
  const scaled = value / step.value;
  return `${scaled >= 100 ? scaled.toFixed(0) : scaled.toFixed(scaled >= 10 ? 1 : 2).replace(/\.?0+$/, '')}${step.suffix}`;
}

/** A size in its unit: "1.2T tokens", "825.18 GiB", "8.01M documents". */
export function formatDatasetSize(value: number, unit: DatasetUnit): string {
  if (unit === 'GiB' || unit === 'GB') {
    return `${value.toLocaleString('en-US', { maximumFractionDigits: 2 })} ${unit}`;
  }
  return `${compact(value)} ${unit}`;
}
