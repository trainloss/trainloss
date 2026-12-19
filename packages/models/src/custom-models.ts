import { checkConfig } from './config-check';
import { LANDMARK_MODELS } from './landmarks';
import { analyzeNetwork, type NetworkLayer, type NetworkSpec } from './network';
import { NETWORK_LANDMARKS } from './network-landmarks';
import { countParameters, formatParameters } from './params';
import { PAPERS, type ModelPapers, type Paper } from './papers';
import { isRecognizedModelType, type ModelConfig } from './spec';

/**
 * Model entries made from a paper, usually by the agent: the same facts the built-in
 * landmarks carry (who made the model, when, on what data, the papers behind it) and an
 * architecture TrainLoss can draw, either as a transformer configuration or as layers.
 * They are stored as JSON outside the app, so this module checks every field of one before
 * it is saved or shown.
 */

export const CUSTOM_PREFIX = 'custom:';

export function customSource(id: string): string {
  return `${CUSTOM_PREFIX}${id}`;
}

/** The entry's id for a `custom:` source, or null for any other source. */
export function customIdOf(source: string): string | null {
  return source.startsWith(CUSTOM_PREFIX) ? source.slice(CUSTOM_PREFIX.length) : null;
}

export type CustomArchitecture =
  | {
      kind: 'transformer';
      /** A Hugging Face style `config.json`, keeping the keys that describe the architecture. */
      config: ModelConfig;
    }
  | {
      kind: 'network';
      /** What one example is, such as "32 × 32 grayscale digit". */
      input: string;
      /** What the network gives back, such as "10 digit classes". */
      output: string;
      network: NetworkSpec;
    };

export interface CustomModel {
  /** Lowercase letters, digits and hyphens; the model's source is `custom:<id>`. */
  id: string;
  name: string;
  organization: string;
  released: number;
  /** What the model is and what sets it apart, in a sentence or two. */
  summary: string;
  trainingData: string;
  /** Pretraining tokens as the paper states them, or null. */
  trainingTokens: number | null;
  license: string | null;
  /**
   * The Hugging Face repository of the released weights, for a transformer whose paper
   * names one. TrainLoss then reads its weights and tokenizer as it does for the built-in
   * transformers.
   */
  repository: string | null;
  architecture: CustomArchitecture;
  papers: ModelPapers;
  /** Papers whose PDF the user gave, kept with the entry, by id. */
  kept: string[];
  /** When the entry was made, as an ISO 8601 time. */
  createdAt: string;
}

export type CustomModelCheck =
  | {
      ok: true;
      model: CustomModel;
      /**
       * PDFs in the project to keep with the entry's papers, by paper id. They come from a
       * paper's `file` field, which is not stored.
       */
      files: Record<string, string>;
    }
  | { ok: false; problems: string[] };

const ID = /^[a-z0-9][a-z0-9-]{1,63}$/;
const REPOSITORY = /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/;
const PAPER_ID = /^[a-z0-9][a-z0-9-]{0,63}$/;
const ACTIVATIONS = [
  'threshold',
  'sigmoid',
  'tanh',
  'scaled-tanh',
  'relu',
  'gelu',
  'softmax',
  'rbf',
  'linear',
] as const;
const NETWORK_IDS = new Set(NETWORK_LANDMARKS.map((model) => model.id));

type Json = Record<string, unknown>;

function isObject(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Collects problems against field paths such as `architecture.network.layers[2].kernel`. */
class Checker {
  readonly problems: string[] = [];

  fail(path: string, message: string): void {
    this.problems.push(`${path}: ${message}`);
  }

  text(record: Json, key: string, path: string, max: number, optional = false): string | null {
    const value = record[key];
    if (value === undefined || value === null) {
      if (!optional) this.fail(`${path}${key}`, 'is required');
      return null;
    }
    if (typeof value !== 'string' || !value.trim()) {
      this.fail(`${path}${key}`, 'must be a non-empty string');
      return null;
    }
    if (value.trim().length > max) {
      this.fail(`${path}${key}`, `must be at most ${max} characters`);
      return null;
    }
    return value.trim();
  }

  integer(
    record: Json,
    key: string,
    path: string,
    min: number,
    max: number,
    optional = false,
  ): number | null {
    const value = record[key];
    if (value === undefined) {
      if (!optional) this.fail(`${path}${key}`, 'is required');
      return null;
    }
    if (typeof value !== 'number' || !Number.isInteger(value) || value < min || value > max) {
      this.fail(`${path}${key}`, `must be a whole number from ${min} to ${max}`);
      return null;
    }
    return value;
  }

  choice<T extends string>(
    record: Json,
    key: string,
    path: string,
    options: readonly T[],
    optional = false,
  ): T | null {
    const value = record[key];
    if (value === undefined) {
      if (!optional) this.fail(`${path}${key}`, 'is required');
      return null;
    }
    if (typeof value !== 'string' || !options.includes(value as T)) {
      this.fail(`${path}${key}`, `must be one of ${options.join(', ')}`);
      return null;
    }
    return value as T;
  }

  boolean(record: Json, key: string, path: string): void {
    const value = record[key];
    if (value !== undefined && typeof value !== 'boolean') {
      this.fail(`${path}${key}`, 'must be true or false');
    }
  }

  /** Flags keys the format does not have, which are usually misspellings. */
  known(record: Json, path: string, keys: readonly string[]): void {
    for (const key of Object.keys(record)) {
      if (!keys.includes(key)) this.fail(`${path}${key}`, 'is not a field of this format');
    }
  }
}

const LAYER_BASE = ['kind', 'name', 'group', 'note'] as const;
const LAYER_FIELDS: Record<NetworkLayer['kind'], readonly string[]> = {
  input: ['shape', 'description'],
  dense: ['units', 'bias', 'activation', 'fixed', 'shares'],
  conv: [
    'filters',
    'kernel',
    'stride',
    'padding',
    'groups',
    'inputsPerFilter',
    'table',
    'bias',
    'activation',
  ],
  pool: ['op', 'size', 'stride', 'padding', 'activation'],
  'global-pool': [],
  norm: ['op', 'activation'],
  embedding: ['vocab', 'width', 'shares', 'positions'],
  recurrent: ['cell', 'units', 'layers', 'state'],
  residual: ['blocks', 'width', 'expansion', 'stride'],
  transformer: ['role', 'layers', 'heads', 'ffn', 'attends', 'norm'],
};
const LAYER_KINDS = Object.keys(LAYER_FIELDS) as NetworkLayer['kind'][];
const BIG = 1_000_000;

function checkLayer(check: Checker, raw: unknown, path: string): void {
  if (!isObject(raw)) {
    check.fail(path, 'must be an object');
    return;
  }
  const kind = check.choice(raw, 'kind', `${path}.`, LAYER_KINDS);
  check.text(raw, 'name', `${path}.`, 60);
  check.text(raw, 'group', `${path}.`, 60, true);
  check.text(raw, 'note', `${path}.`, 400, true);
  if (!kind) return;
  check.known(raw, `${path}.`, [...LAYER_BASE, ...LAYER_FIELDS[kind]]);
  const at = `${path}.`;
  switch (kind) {
    case 'input': {
      const shape = raw['shape'];
      if (
        !Array.isArray(shape) ||
        shape.length < 1 ||
        shape.length > 3 ||
        !shape.every((size) => Number.isInteger(size) && (size as number) >= 1)
      ) {
        check.fail(
          `${at}shape`,
          'must be 1 to 3 whole numbers: [values] or [channels, height, width]',
        );
      }
      check.text(raw, 'description', at, 200);
      break;
    }
    case 'dense':
      check.integer(raw, 'units', at, 1, BIG);
      check.boolean(raw, 'bias', at);
      check.choice(raw, 'activation', at, ACTIVATIONS, true);
      check.boolean(raw, 'fixed', at);
      check.text(raw, 'shares', at, 60, true);
      break;
    case 'conv': {
      check.integer(raw, 'filters', at, 1, 65_536);
      check.integer(raw, 'kernel', at, 1, 64);
      check.integer(raw, 'stride', at, 1, 64, true);
      check.integer(raw, 'padding', at, 0, 64, true);
      check.integer(raw, 'groups', at, 1, 65_536, true);
      const inputs = raw['inputsPerFilter'];
      if (
        inputs !== undefined &&
        !(Number.isInteger(inputs) && (inputs as number) >= 1) &&
        !(Array.isArray(inputs) && inputs.every((size) => Number.isInteger(size) && size >= 1))
      ) {
        check.fail(`${at}inputsPerFilter`, 'must be a whole number or a list of them');
      }
      const table = raw['table'];
      if (
        table !== undefined &&
        !(
          Array.isArray(table) &&
          table.every(
            (row) => Array.isArray(row) && row.every((map) => Number.isInteger(map) && map >= 0),
          )
        )
      ) {
        check.fail(`${at}table`, 'must list, for each filter, the input maps it reads');
      }
      check.choice(raw, 'bias', at, ['map', 'unit', 'none'] as const, true);
      check.choice(raw, 'activation', at, ACTIVATIONS, true);
      break;
    }
    case 'pool':
      check.choice(raw, 'op', at, ['max', 'average', 'subsample'] as const);
      check.integer(raw, 'size', at, 1, 64);
      check.integer(raw, 'stride', at, 1, 64, true);
      check.integer(raw, 'padding', at, 0, 64, true);
      check.choice(raw, 'activation', at, ACTIVATIONS, true);
      break;
    case 'global-pool':
      break;
    case 'norm':
      check.choice(raw, 'op', at, ['batch', 'layer', 'local-response'] as const);
      check.choice(raw, 'activation', at, ACTIVATIONS, true);
      break;
    case 'embedding': {
      check.integer(raw, 'vocab', at, 1, 10_000_000);
      check.integer(raw, 'width', at, 1, 65_536);
      check.text(raw, 'shares', at, 60, true);
      const positions = raw['positions'];
      if (positions !== undefined) {
        const valid =
          isObject(positions) &&
          (positions['kind'] === 'sinusoidal' ||
            (positions['kind'] === 'learned' &&
              Number.isInteger(positions['length']) &&
              (positions['length'] as number) >= 1));
        if (!valid) {
          check.fail(
            `${at}positions`,
            'must be {"kind": "sinusoidal"} or {"kind": "learned", "length": <positions>}',
          );
        }
      }
      break;
    }
    case 'recurrent':
      check.choice(raw, 'cell', at, ['lstm', 'gru', 'simple'] as const);
      check.integer(raw, 'units', at, 1, 65_536);
      check.integer(raw, 'layers', at, 1, 64);
      check.text(raw, 'state', at, 60, true);
      break;
    case 'residual':
      check.integer(raw, 'blocks', at, 1, 64);
      check.integer(raw, 'width', at, 1, 65_536);
      check.integer(raw, 'expansion', at, 1, 64);
      check.integer(raw, 'stride', at, 1, 8);
      break;
    case 'transformer':
      check.choice(raw, 'role', at, ['encoder', 'decoder'] as const);
      check.integer(raw, 'layers', at, 1, 256);
      check.integer(raw, 'heads', at, 1, 256);
      check.integer(raw, 'ffn', at, 1, 262_144);
      check.text(raw, 'attends', at, 60, true);
      check.choice(raw, 'norm', at, ['post', 'pre'] as const);
      break;
  }
}

function checkArchitecture(check: Checker, raw: unknown): CustomArchitecture | null {
  const path = 'architecture';
  if (!isObject(raw)) {
    check.fail(path, 'must be an object with "kind": "transformer" or "network"');
    return null;
  }
  const kind = check.choice(raw, 'kind', `${path}.`, ['transformer', 'network'] as const);
  if (kind === 'transformer') {
    check.known(raw, `${path}.`, ['kind', 'config']);
    const config = raw['config'];
    if (!isObject(config)) {
      check.fail(`${path}.config`, 'must be an object, as in a config.json');
      return null;
    }
    const type = config['model_type'];
    if (typeof type !== 'string' || !isRecognizedModelType(type)) {
      check.fail(
        `${path}.config.model_type`,
        `must be one of ${TRANSFORMER_FAMILIES.join(', ')}; pick the family whose design the paper follows`,
      );
      return null;
    }
    const { spec, problems } = checkConfig(config);
    for (const problem of problems) check.fail(`${path}.config`, problem);
    if (spec && !problems.length) {
      for (const [label, value] of [
        ['vocabulary size', spec.vocabSize],
        ['MLP size', spec.intermediateSize],
        ['context length', spec.contextLength],
      ] as const) {
        if (!Number.isInteger(value) || value < 1) {
          check.fail(`${path}.config`, `The ${label} must be a whole number of at least 1.`);
        }
      }
    }
    return { kind, config };
  }
  if (kind === 'network') {
    check.known(raw, `${path}.`, ['kind', 'input', 'output', 'network']);
    const input = check.text(raw, 'input', `${path}.`, 120);
    const output = check.text(raw, 'output', `${path}.`, 120);
    const network = checkNetworkLayers(check, raw['network'], `${path}.network`);
    if (!network || !input || !output) return null;
    return { kind, input, output, network };
  }
  return null;
}

function checkNetworkLayers(check: Checker, network: unknown, path: string): NetworkSpec | null {
  const layers = isObject(network) ? network['layers'] : undefined;
  if (!isObject(network) || !Array.isArray(layers) || !layers.length) {
    check.fail(path, 'must be {"layers": [...]} with at least one layer');
    return null;
  }
  check.known(network, `${path}.`, ['layers']);
  if (layers.length > 400) check.fail(`${path}.layers`, 'must have at most 400 layers');
  const before = check.problems.length;
  layers.forEach((layer, index) => checkLayer(check, layer, `${path}.layers[${index}]`));
  if (check.problems.length > before) return null;
  const first = layers[0] as NetworkLayer;
  if (first.kind !== 'input' && first.kind !== 'embedding') {
    check.fail(`${path}.layers[0]`, 'must be an input or an embedding layer');
    return null;
  }
  const names = layers.map((layer) => (layer as NetworkLayer).name);
  const repeated = names.find((name, index) => names.indexOf(name) !== index);
  if (repeated) check.fail(`${path}.layers`, `two layers are named ${repeated}`);
  try {
    const analysis = analyzeNetwork({ layers: layers as NetworkLayer[] });
    if (!analysis.total) check.fail(path, 'has no trained parameters');
  } catch (error) {
    check.fail(path, error instanceof Error ? error.message : String(error));
  }
  return check.problems.length > before ? null : { layers: layers as NetworkLayer[] };
}

/** Checks a network's layers the way a model entry's are checked. */
export function checkNetwork(raw: unknown): { network: NetworkSpec | null; problems: string[] } {
  const check = new Checker();
  const network = checkNetworkLayers(check, raw, 'network');
  return { network: check.problems.length ? null : network, problems: check.problems };
}

const PAPER_FIELDS = [
  'id',
  'title',
  'authors',
  'year',
  'venue',
  'identifier',
  'contribution',
  'pdf',
  'file',
] as const;

function checkPapers(
  check: Checker,
  raw: unknown,
  thisYear: number,
): { papers: ModelPapers; files: Record<string, string> } | null {
  if (!isObject(raw)) {
    check.fail('papers', 'must be {"introduced": [...], "foundations": [...]}');
    return null;
  }
  check.known(raw, 'papers.', ['introduced', 'foundations']);
  const files: Record<string, string> = {};
  const seen = new Set<string>();
  const list = (key: 'introduced' | 'foundations'): Paper[] => {
    const entries = raw[key] ?? [];
    if (!Array.isArray(entries)) {
      check.fail(`papers.${key}`, 'must be a list');
      return [];
    }
    if (key === 'introduced' && !entries.length) {
      check.fail('papers.introduced', 'must name the paper that introduced the model');
    }
    const papers: Paper[] = [];
    entries.forEach((entry, index) => {
      const path = `papers.${key}[${index}]`;
      if (typeof entry === 'string') {
        const known = PAPERS.get(entry);
        if (!known) check.fail(path, `no built-in paper is called ${entry}`);
        else if (seen.has(known.id)) check.fail(path, `${known.id} is listed twice`);
        else {
          seen.add(known.id);
          papers.push(known);
        }
        return;
      }
      if (!isObject(entry)) {
        check.fail(path, 'must be a built-in paper id or a paper object');
        return;
      }
      check.known(entry, `${path}.`, PAPER_FIELDS);
      const at = `${path}.`;
      const id = entry['id'];
      if (typeof id !== 'string' || !PAPER_ID.test(id)) {
        check.fail(`${at}id`, 'must be lowercase letters, digits and hyphens, such as smith-2025');
        return;
      }
      if (seen.has(id)) {
        check.fail(`${at}id`, `${id} is listed twice`);
        return;
      }
      seen.add(id);
      const title = check.text(entry, 'title', at, 300);
      const authors = check.text(entry, 'authors', at, 300);
      const year = check.integer(entry, 'year', at, 1900, thisYear + 1);
      const venue = check.text(entry, 'venue', at, 200);
      const identifier =
        entry['identifier'] === null ? null : check.text(entry, 'identifier', at, 120, true);
      const contribution = check.text(entry, 'contribution', at, 600);
      const pdf = check.text(entry, 'pdf', at, 500, true);
      if (pdf && !/^https?:\/\/\S+$/.test(pdf)) check.fail(`${at}pdf`, 'must be a web address');
      const file = check.text(entry, 'file', at, 500, true);
      if (file && !/\.pdf$/i.test(file)) check.fail(`${at}file`, 'must be a PDF file');
      if (file) files[id] = file;
      if (title && authors && year !== null && venue && contribution) {
        papers.push({
          id,
          title,
          authors,
          year,
          venue,
          identifier,
          contribution,
          ...(pdf ? { pdf } : {}),
        });
      }
    });
    return papers;
  };
  const introduced = list('introduced');
  const foundations = list('foundations').sort((a, b) => a.year - b.year);
  return { papers: { introduced, foundations }, files };
}

const ENTRY_FIELDS = [
  'id',
  'name',
  'organization',
  'released',
  'summary',
  'trainingData',
  'trainingTokens',
  'license',
  'repository',
  'architecture',
  'papers',
  'kept',
  'createdAt',
] as const;

/** Checks an entry against the format, and gives it back with its papers filled in. */
export function checkCustomModel(raw: unknown, now = new Date()): CustomModelCheck {
  const check = new Checker();
  if (!isObject(raw)) return { ok: false, problems: ['The entry must be a JSON object.'] };
  check.known(raw, '', ENTRY_FIELDS);
  const id = raw['id'];
  if (typeof id !== 'string' || !ID.test(id)) {
    check.fail('id', 'must be 2 to 64 lowercase letters, digits and hyphens, such as mamba-130m');
  } else if (NETWORK_IDS.has(id)) {
    check.fail('id', `${id} is a built-in model; choose another id`);
  }
  const thisYear = now.getFullYear();
  const name = check.text(raw, 'name', '', 80);
  const organization = check.text(raw, 'organization', '', 120);
  const released = check.integer(raw, 'released', '', 1940, thisYear + 1);
  const summary = check.text(raw, 'summary', '', 600);
  const trainingData = check.text(raw, 'trainingData', '', 300);
  const tokens = raw['trainingTokens'];
  if (
    tokens !== undefined &&
    tokens !== null &&
    !(typeof tokens === 'number' && Number.isFinite(tokens) && tokens > 0)
  ) {
    check.fail('trainingTokens', 'must be a positive number or null');
  }
  const license = raw['license'] == null ? null : check.text(raw, 'license', '', 80, true);
  const repository =
    raw['repository'] == null ? null : check.text(raw, 'repository', '', 120, true);
  if (repository && !REPOSITORY.test(repository)) {
    check.fail('repository', 'must be a Hugging Face repository such as EleutherAI/pythia-70m');
  }
  const architecture = checkArchitecture(check, raw['architecture']);
  if (repository && architecture && architecture.kind !== 'transformer') {
    check.fail('repository', 'is for transformer entries; a network entry has none');
  }
  const papers = checkPapers(check, raw['papers'], thisYear);
  const keptRaw = raw['kept'] ?? [];
  if (!Array.isArray(keptRaw) || !keptRaw.every((entry) => typeof entry === 'string')) {
    check.fail('kept', 'must be a list of paper ids');
  }
  if (
    check.problems.length ||
    typeof id !== 'string' ||
    !name ||
    !organization ||
    released === null ||
    !summary ||
    !trainingData ||
    !architecture ||
    !papers
  ) {
    return {
      ok: false,
      problems: check.problems.length ? check.problems : ['The entry is incomplete.'],
    };
  }
  const createdAt =
    typeof raw['createdAt'] === 'string' && !Number.isNaN(Date.parse(raw['createdAt']))
      ? raw['createdAt']
      : now.toISOString();
  const own = new Set(
    [...papers.papers.introduced, ...papers.papers.foundations]
      .map((paper) => paper.id)
      .filter((paperId) => !PAPERS.has(paperId)),
  );
  const kept = [...new Set([...(keptRaw as string[]), ...Object.keys(papers.files)])].filter(
    (paperId) => own.has(paperId),
  );
  return {
    ok: true,
    model: {
      id,
      name,
      organization,
      released,
      summary,
      trainingData,
      trainingTokens: typeof tokens === 'number' ? tokens : null,
      license,
      repository,
      architecture,
      papers: papers.papers,
      kept,
      createdAt,
    },
    files: papers.files,
  };
}

/** The parameter count of an entry, as the model views count it. */
export function customParameters(model: CustomModel): number {
  return model.architecture.kind === 'transformer'
    ? countParameters(checkConfig(model.architecture.config).spec!).total
    : analyzeNetwork(model.architecture.network).total;
}

/** The `model_type` values TrainLoss can draw. */
export const TRANSFORMER_FAMILIES: readonly string[] = [
  'gpt2',
  'openai-gpt',
  'gpt_neo',
  'gpt_neox',
  'opt',
  'bert',
  'llama',
  'mistral',
  'qwen2',
  'qwen3',
  'olmo2',
];

const FAMILY_NOTES: Record<string, string> = {
  gpt2: 'learned positions, LayerNorm before each sublayer, GELU MLP, tied embeddings',
  'openai-gpt': 'GPT-1: learned positions, LayerNorm after each residual add',
  gpt_neo: 'GPT-2 layout with alternating global and local (windowed) attention layers',
  gpt_neox: 'rotary positions on part of each head, attention and MLP in parallel',
  opt: 'learned positions with an offset of 2, ReLU MLP; word_embed_proj_dim for a narrower embedding',
  bert: 'encoder: bidirectional attention, segment embeddings, LayerNorm after each residual add',
  llama: 'rotary positions, RMSNorm before each sublayer, SwiGLU MLP, grouped-query attention',
  mistral: 'Llama layout with sliding_window attention',
  qwen2: 'Llama layout with biases on the query, key and value projections',
  qwen3: 'Llama layout with RMSNorm on each head’s queries and keys',
  olmo2: 'Llama layout that normalizes each sublayer’s output, and the queries and keys',
};

/** A built-in model of each family, whose configuration shows the keys that family uses. */
function familyExamples(): string[] {
  const lines: string[] = [];
  for (const family of TRANSFORMER_FAMILIES) {
    const example = LANDMARK_MODELS.find((model) => model.config['model_type'] === family);
    const note = FAMILY_NOTES[family] ?? '';
    lines.push(`- ${family}: ${note}.`);
    if (example) lines.push(`  Example, ${example.name}: ${JSON.stringify(example.config)}`);
    else if (family === 'mistral') {
      lines.push('  Same keys as llama, plus "sliding_window": <tokens each layer attends to>.');
    }
  }
  return lines;
}

/**
 * The format as the agent reads it before writing an entry: every field, the transformer
 * families and layer kinds TrainLoss draws, examples, and the built-in papers to cite.
 */
export function customModelGuide(): string {
  const lenet = NETWORK_LANDMARKS.find((model) => model.id === 'lenet-5')!;
  const papers = [...PAPERS.values()].map(
    (paper) => `- ${paper.id}: ${paper.title} (${paper.year})`,
  );
  return [
    '# Model entry format',
    '',
    'A model entry is one JSON object. TrainLoss checks it, lists it under Your models in the Models view, draws its architecture in 3D, counts its parameters and shows its papers. A network entry runs with seeded untrained weights and exports as a PyTorch project; a transformer entry with a repository gets the weights, tokenizer, pass and project export of that checkpoint. Write only what the paper (or the released model it points to) states. Where the paper leaves a value out, use the value of the released checkpoint if the paper names one; otherwise pick the usual value for the family and say so in the summary.',
    '',
    '## Fields',
    '- id: 2 to 64 lowercase letters, digits and hyphens, such as "mamba-130m". Saving an entry with an existing id replaces it.',
    '- name: the model as the paper names it, with its size, such as "Pythia-160M".',
    '- organization: who released it.',
    '- released: the year, as a number.',
    '- summary: what the model is and what sets it apart, in a sentence or two. Mention any part of the design TrainLoss cannot draw exactly.',
    '- trainingData: the pretraining data as the paper describes it.',
    '- trainingTokens: pretraining tokens as a number (300e9 for 300B), or null when the paper gives no single number.',
    '- license: the license of the released weights, or null.',
    '- repository: for a transformer, the Hugging Face repository of the released weights ("owner/name") when the paper or its model card names one; otherwise null. Read it first with describe_model("hf:owner/name"): saving checks that its config.json gives the same parameter count as the architecture.',
    '- architecture: one of the two forms below.',
    '- papers: {"introduced": [...], "foundations": [...]}. "introduced" lists the paper that introduced the model; "foundations" the earlier work its design rests on. Each item is either the id of a built-in paper (a string, see the list at the end) or a paper object:',
    '  {"id": "smith-2025", "title": "...", "authors": "A. Smith, B. Jones, et al.", "year": 2025, "venue": "arXiv", "identifier": "arXiv:2501.01234", "contribution": "What the paper contributed, in a sentence or two."}',
    '  "identifier" is an arXiv number (arXiv:NNNN.NNNNN), a DOI (doi:...) or null; papers with an arXiv number open from arXiv. Add "pdf": "<web address>" for an open copy elsewhere, or "file": "<path in the project>.pdf" for a PDF the user has, which TrainLoss keeps with the entry.',
    '',
    '## Transformer architecture',
    '{"kind": "transformer", "config": {...}} where config is a Hugging Face style config.json with the keys that describe the architecture. "model_type" must be one of these families; choose the one whose design the paper follows:',
    ...familyExamples(),
    'Common keys: hidden_size (or n_embd), num_hidden_layers (or n_layer), num_attention_heads (or n_head), num_key_value_heads for grouped-query attention, intermediate_size for the MLP width, vocab_size, max_position_embeddings (or n_positions), hidden_act, rope_theta, tie_word_embeddings, head_dim when heads are not hidden_size / num_attention_heads.',
    '',
    '## Network architecture',
    '{"kind": "network", "input": "32 × 32 grayscale digit", "output": "10 digit classes", "network": {"layers": [...]}} for networks that are not one of the transformer families: perceptrons, convolutional networks, recurrent networks and encoder-decoder transformers. Layers run in order; each has "kind", "name" (as the paper names it), and optionally "group" (a section such as "Block 2") and "note". Layer kinds and their fields (? marks optional):',
    '- input: shape ([values] or [channels, height, width]), description',
    '- dense: units, bias?, activation?, fixed? (true for untrained connections), shares? (the embedding whose table it reuses)',
    '- conv: filters, kernel, stride? (1), padding? (0), groups?, inputsPerFilter?, table?, bias? (map | unit | none), activation?',
    '- pool: op (max | average | subsample), size, stride?, padding?, activation?',
    '- global-pool: no fields',
    '- norm: op (batch | layer | local-response), activation?',
    '- embedding: vocab, width, shares?, positions? ({"kind": "sinusoidal"} or {"kind": "learned", "length": N})',
    '- recurrent: cell (lstm | gru | simple), units, layers, state? (the layer whose final state starts it)',
    '- residual: blocks, width, expansion, stride (a stage of ResNet bottleneck blocks)',
    '- transformer: role (encoder | decoder), layers, heads, ffn, norm (post | pre), attends? (the encoder a decoder reads)',
    `Activations: ${ACTIVATIONS.join(', ')}.`,
    `Example, LeNet-5: ${JSON.stringify(lenet.network)}`,
    '',
    '## Built-in papers',
    ...papers,
  ].join('\n');
}

/** One line about an entry, for lists. */
export function describeCustomModel(model: CustomModel): string {
  const kind =
    model.architecture.kind === 'transformer'
      ? `${String(model.architecture.config['model_type'])} transformer`
      : 'network';
  return `${model.name} (${model.organization}, ${model.released}): ${kind}, ${formatParameters(customParameters(model))} parameters`;
}
