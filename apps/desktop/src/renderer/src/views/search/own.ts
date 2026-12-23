import {
  analyzeNetwork,
  countParameters,
  customParameters,
  customSource,
  DOCUMENTED_DATASETS,
  formatDatasetSize,
  formatParameters,
  LANDMARK_MODELS,
  NETWORK_LANDMARKS,
  networkSource,
  PAPERS,
  paperPdf,
  specFromConfig,
  type CustomModel,
  type Paper,
} from '@trainloss/models';
import {
  arxivId,
  EXACT_MATCH,
  matchScore,
  modelFit,
  type HubKind,
  type HubModel,
  type LocalDataset,
  type LocalModel,
} from '@shared/hub';
import { hubSource } from '@shared/models';
import { paperKey } from '@shared/papers';
import { formatBytes } from '../../lib/format';
import { basename } from '../../lib/paths';
import type { EditorInput } from '../../state/editors';
import { catalogSource } from '../dataset/composition';
import { inRange, type Filters } from './filters';

/** Something TrainLoss has without the Hub: on this computer, or built into the app. */
export interface OwnEntry {
  kind: HubKind;
  /** A model's source, a dataset's folder or a paper's key. */
  id: string;
  name: string;
  /** Where it is, such as "In this folder". */
  place: string;
  /** What is known of it, for the line under its name. */
  facts: string[];
  /** The same as a list with labels, for the details. */
  rows: [label: string, value: string][];
  /** What it is on the Hub: a repository, or a paper's arXiv number. */
  hub: string | null;
  /** Where its files are, for what is on the disk. */
  path: string | null;
  about: string | null;
  parameters: number | null;
  /** Whether text can be run through a model. */
  runs: boolean;
  /** Other words that find it. */
  words: string;
  open: EditorInput;
  /** Listed without a search too, because it is the user's own. */
  mine: boolean;
}

const PLACES = {
  project: 'In this folder',
  cache: 'Downloaded',
  downloaded: 'Downloaded',
  recent: 'Opened before',
} as const;

const some = (...facts: (string | null | false)[]): string[] =>
  facts.filter((fact): fact is string => Boolean(fact));

const labelled = (...rows: [string, string | null][]): [string, string][] =>
  rows.filter((row): row is [string, string] => Boolean(row[1]));

function localModel(model: LocalModel): OwnEntry {
  const parameters = model.parameters ? formatParameters(model.parameters) : null;
  const size = model.bytes ? formatBytes(model.bytes) : null;
  return {
    kind: 'models',
    id: model.source,
    name: model.name,
    place: PLACES[model.place],
    facts: some(parameters, model.type, size),
    rows: labelled(
      ['Parameters', model.parameters?.toLocaleString('en-US') ?? null],
      ['Type', model.type],
      ['Weights', size],
    ),
    hub: model.repository,
    path: model.path,
    about: null,
    parameters: model.parameters,
    // What weights they are does not matter here: only ones it reads are listed.
    runs: modelFit({ type: model.type, weights: 'pytorch', quantized: false }) === 'runs',
    words: model.type ?? '',
    open: { kind: 'model', source: model.source },
    mine: true,
  };
}

function customModel(model: CustomModel): OwnEntry {
  const source = customSource(model.id);
  const parameters = customParameters(model);
  return {
    kind: 'models',
    id: source,
    name: model.name,
    place: 'Your model',
    facts: some(formatParameters(parameters), String(model.released)),
    rows: labelled(
      ['Parameters', parameters.toLocaleString('en-US')],
      ['Organization', model.organization],
      ['Released', String(model.released)],
      ['Training data', model.trainingData],
    ),
    hub: null,
    path: null,
    about: model.summary,
    parameters,
    runs: model.architecture.kind === 'network' || model.repository !== null,
    words: `${model.organization} ${model.repository ?? ''}`,
    open: { kind: 'model', source },
    mine: true,
  };
}

/** The models built into TrainLoss, which only show when a search finds them. */
const BUILT_IN_MODELS: readonly OwnEntry[] = [
  ...NETWORK_LANDMARKS.map((model): OwnEntry => {
    const parameters = analyzeNetwork(model.network).total;
    return {
      kind: 'models',
      id: networkSource(model.id),
      name: model.name,
      place: 'Built in',
      facts: some(formatParameters(parameters), String(model.released)),
      rows: labelled(
        ['Parameters', parameters.toLocaleString('en-US')],
        ['Organization', model.organization],
        ['Released', String(model.released)],
        ['Input', model.input],
        ['Output', model.output],
        ['Training data', model.trainingData],
      ),
      hub: null,
      path: null,
      about: model.note ?? null,
      parameters,
      runs: true,
      words: `${model.organization} ${model.id}`,
      open: { kind: 'model', source: networkSource(model.id) },
      mine: false,
    };
  }),
  ...LANDMARK_MODELS.map((model): OwnEntry => {
    const parameters = countParameters(specFromConfig(model.config)).total;
    return {
      kind: 'models',
      id: hubSource(model.id),
      name: model.name,
      place: 'Built in',
      facts: some(formatParameters(parameters), String(model.released)),
      rows: labelled(
        ['Parameters', parameters.toLocaleString('en-US')],
        ['Organization', model.organization],
        ['Released', String(model.released)],
        ['Training data', model.trainingData],
      ),
      hub: model.id,
      path: null,
      about: null,
      parameters,
      runs: true,
      words: `${model.organization} ${model.id} ${String(model.config['model_type'])}`,
      open: { kind: 'model', source: hubSource(model.id) },
      mine: false,
    };
  }),
];

const COUNTED = new Map(BUILT_IN_MODELS.map(({ hub, parameters }) => [hub, parameters]));

/**
 * How many parameters a model on the Hub has. The Hub counts everything in the files, and
 * those of some models hold more than parameters, so a built-in one is counted here.
 */
export function parametersOnHub({ id, parameters }: HubModel): number | null {
  return COUNTED.get(id) ?? parameters;
}

function localDataset(dataset: LocalDataset): OwnEntry {
  const files = `${dataset.files.toLocaleString('en-US')} ${dataset.files === 1 ? 'file' : 'files'}`;
  return {
    kind: 'datasets',
    id: dataset.path,
    name: dataset.name,
    place: PLACES[dataset.place],
    facts: some(files, formatBytes(dataset.bytes)),
    rows: labelled(['Files', files], ['Size', formatBytes(dataset.bytes)]),
    hub: dataset.repository,
    path: dataset.path,
    about: null,
    parameters: null,
    runs: false,
    words: `${dataset.repository ?? ''} ${basename(dataset.path)}`,
    open: { kind: 'dataset', source: dataset.path },
    mine: true,
  };
}

const CATALOG: readonly OwnEntry[] = DOCUMENTED_DATASETS.map((dataset) => {
  const size = formatDatasetSize(dataset.total, dataset.unit);
  return {
    kind: 'datasets',
    id: catalogSource(dataset.id),
    name: dataset.name,
    place: 'Built in',
    facts: some(size, String(dataset.year)),
    rows: labelled(
      ['Size', size],
      ['Released', String(dataset.year)],
      ['License', dataset.license],
      ['Parts', dataset.components.length > 1 ? String(dataset.components.length) : null],
    ),
    hub: dataset.id,
    path: null,
    about: null,
    parameters: null,
    runs: false,
    words: dataset.id,
    open: { kind: 'dataset', source: catalogSource(dataset.id) },
    mine: false,
  };
});

const BUILT_IN_PAPERS: readonly OwnEntry[] = [...PAPERS.values()]
  .filter((paper: Paper) => paperPdf(paper))
  .map((paper) => {
    const key = paperKey({ kind: 'builtin', id: paper.id });
    return {
      kind: 'papers',
      id: key,
      name: paper.title,
      place: 'Built in',
      facts: some(paper.authors, String(paper.year)),
      rows: labelled(
        ['Authors', paper.authors],
        ['Published', `${paper.venue}, ${paper.year}`],
        ['Identifier', paper.identifier],
      ),
      hub: arxivId(paper.identifier ?? ''),
      path: null,
      about: paper.contribution,
      parameters: null,
      runs: false,
      words: `${paper.authors} ${paper.year}`,
      open: { kind: 'paper', key, title: paper.title },
      mine: false,
    };
  });

export interface Library {
  models: readonly LocalModel[];
  datasets: readonly LocalDataset[];
  customs: readonly CustomModel[];
}

/** Everything TrainLoss has of a kind without the Hub, the user's own first. */
export function ownEntries(kind: HubKind, library: Library): OwnEntry[] {
  switch (kind) {
    case 'models': {
      const local = library.models.map(localModel);
      const here = new Set(local.map(({ id }) => id));
      return [
        ...local,
        ...library.customs.map(customModel),
        ...BUILT_IN_MODELS.filter(({ id }) => !here.has(id)),
      ];
    }
    case 'datasets':
      return [...library.datasets.map(localDataset), ...CATALOG];
    case 'papers':
      return [...BUILT_IN_PAPERS];
  }
}

/**
 * The entries that answer a search: one of just that name first, then the user's own, then
 * what is built in. Without words that is what the user has, and with a filter only the Hub
 * can check, nothing.
 */
export function matchingEntries(
  entries: readonly OwnEntry[],
  text: string,
  filters: Filters,
): OwnEntry[] {
  const { task, license, language, rows, modality, related, parameters, show } = filters;
  if (task || license || language || rows || modality || related) return [];
  const words = text.trim();
  return entries
    .map((entry) => ({ entry, score: words ? matchScore(words, entry.name, entry.words) : 1 }))
    .filter(
      ({ entry, score }) =>
        score > 0 &&
        (words || entry.mine) &&
        inRange(entry.parameters, parameters) &&
        (show !== 'runs' || entry.runs),
    )
    .sort(
      (a, b) =>
        Number(b.score >= EXACT_MATCH) - Number(a.score >= EXACT_MATCH) ||
        Number(b.entry.mine) - Number(a.entry.mine) ||
        b.score - a.score,
    )
    .map(({ entry }) => entry);
}
