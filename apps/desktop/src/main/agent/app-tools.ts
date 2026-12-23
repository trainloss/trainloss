import { isAbsolute, resolve } from 'node:path';
import {
  activationLabel,
  analyzeNetwork,
  attentionLabel,
  checkCustomModel,
  countParameters,
  customIdOf,
  customModelGuide,
  customSource,
  describeCustomModel,
  formatParameters,
  formatShape,
  LANDMARK_MODELS,
  NETWORK_LANDMARKS,
  networkLandmarkFor,
  networkSource,
  PAPERS,
  paperPdf,
  papersFor,
  specFromConfig,
  type ModelConfig,
  type ModelPapers,
  type NetworkSpec,
} from '@trainloss/models';
import { MODEL_VIEW_MODES, type ModelViewMode } from '@shared/app-commands';
import { hubSource, REPO_PATTERN } from '@shared/models';
import { paperKey, parsePaperKey, type PaperRef, type PdfSource } from '@shared/papers';
import { askApp } from '../app-bridge';
import { announceCustomModels, customModels, deleteCustomModel } from '../custom-models';
import { inspectModel } from '../models';
import { papers } from '../papers';
import { currentWorkspace, workspacePath } from '../workspace';
import { HUB_TOOLS, HUB_TOOLS_GUIDE } from './hub-tools';
import { toolSchema as schema } from './input';
import type { Tool } from './types';

/**
 * Tools that work TrainLoss itself rather than the project's files: what is open, the
 * models and their architecture, the papers behind them, model entries made from a paper, and
 * the Hugging Face Hub. The API agents call them directly; Claude Code and Codex reach them through
 * TrainLoss's MCP server.
 */

/** Text read from a paper per call: about 15,000 tokens. */
const PAPER_CHARACTERS = 60_000;

function percent(part: number, total: number): string {
  return total ? `${((part / total) * 100).toFixed(1)}%` : '0%';
}

/** The architecture a config.json gives, for one TrainLoss may have no description of. */
function describeConfig(config: ModelConfig): string {
  try {
    return describeTransformer(config);
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    return `Model type ${String(config['model_type'] ?? 'not given')}. ${reason}, so it draws this one from its tensor names and shapes.`;
  }
}

function describeTransformer(config: ModelConfig): string {
  const spec = specFromConfig(config);
  const counts = countParameters(spec);
  const heads =
    spec.kvHeads === spec.heads
      ? `${spec.heads} heads of ${spec.headDim}`
      : `${spec.heads} heads of ${spec.headDim}, ${spec.kvHeads} key-value heads`;
  const placement = {
    pre: 'before each sublayer',
    post: 'after each residual add',
    output: 'on each sublayer’s output',
  }[spec.normPlacement];
  const position =
    spec.position === 'rotary'
      ? `rotary${spec.ropeTheta ? ` (θ ${spec.ropeTheta})` : ''}${spec.rotaryFraction < 1 ? ` on ${spec.rotaryFraction * 100}% of each head` : ''}`
      : spec.position;
  const windows = spec.attentionWindows.filter((window) => window !== null).length;
  const parts = Object.entries(counts.components)
    .filter(([, value]) => value > 0)
    .map(([name, value]) => `${name} ${formatParameters(value)} (${percent(value, counts.total)})`);
  return [
    `Architecture: ${spec.stack} transformer, ${spec.modelType} family${spec.recognized ? '' : ' (not recognized; only the common keys were read)'}`,
    `- Layers: ${spec.layers}; width (hidden size): ${spec.hiddenSize}`,
    `- Attention: ${attentionLabel(spec).toLowerCase()}, ${heads}${spec.qkNorm !== 'none' ? `, query and key norm (${spec.qkNorm})` : ''}${windows ? `, ${windows} of ${spec.layers} layers windowed` : ''}`,
    `- MLP: ${activationLabel(spec)}, ${spec.intermediateSize} wide${spec.mlp === 'gated' ? ' (gated: three matrices)' : ''}`,
    `- Norm: ${spec.norm === 'rmsnorm' ? 'RMSNorm' : 'LayerNorm'} ${placement}${spec.parallelResidual ? '; attention and MLP in parallel' : ''}`,
    `- Positions: ${position}; context: ${spec.contextLength} tokens`,
    `- Vocabulary: ${spec.vocabSize} tokens; tied input and output embeddings: ${spec.tiedEmbeddings ? 'yes' : 'no'}`,
    `Parameters: ${counts.total.toLocaleString('en-US')} (${parts.join(', ')})`,
    `config.json: ${JSON.stringify(config)}`,
  ].join('\n');
}

function describeNetwork(network: NetworkSpec): string {
  const analysis = analyzeNetwork(network);
  return [
    'Layers in order, with the shape each gives and its parameters:',
    ...analysis.layers.map(
      (entry) =>
        `- ${entry.layer.name} (${entry.layer.kind}${entry.layer.group ? `, ${entry.layer.group}` : ''}): ${formatShape(entry.output)}${entry.sequence ? ' per token' : ''}, ${entry.parameters.toLocaleString('en-US')}`,
    ),
    `Parameters: ${analysis.total.toLocaleString('en-US')}`,
    `Layers as JSON: ${JSON.stringify(network)}`,
  ].join('\n');
}

function paperLines(found: ModelPapers, owner: string | null, kept: readonly string[]): string[] {
  const line = (paper: ModelPapers['introduced'][number]) => {
    const ref: PaperRef =
      owner && !PAPERS.has(paper.id)
        ? { kind: 'custom', model: owner, id: paper.id }
        : { kind: 'builtin', id: paper.id };
    const copy = paperPdf(paper) || kept.includes(paper.id) ? 'open copy' : 'no open copy';
    return `- ${paperKey(ref)}: ${paper.title} (${paper.authors}, ${paper.year}; ${copy})`;
  };
  return [
    'Introduced in:',
    ...found.introduced.map(line),
    ...(found.foundations.length ? ['Built on:', ...found.foundations.map(line)] : []),
  ];
}

async function resolveLocal(path: string): Promise<string> {
  const root = currentWorkspace()?.root;
  if (!root) throw new Error('No folder is open, so there is no project path to read');
  return workspacePath(isAbsolute(path) ? path : resolve(root, path));
}

/** The model a source names, checked, with what describes it. */
async function findModel(source: string): Promise<{
  source: string;
  name: string;
  facts: string;
  papers: ModelPapers | null;
  owner: string | null;
  /** A model entry's papers that have a copy kept from the user's PDF. */
  kept: string[];
}> {
  const custom = customIdOf(source);
  if (custom !== null) {
    const entry = await customModels().get(custom);
    if (!entry) throw new Error(`There is no model entry ${custom}. list_models lists them.`);
    const architecture = entry.architecture;
    return {
      source,
      name: entry.name,
      owner: entry.id,
      kept: entry.kept,
      papers: entry.papers,
      facts: [
        `${describeCustomModel(entry)}. Made from a paper.`,
        entry.summary,
        `Training data: ${entry.trainingData}`,
        ...(architecture.kind === 'transformer'
          ? [
              entry.repository
                ? `Released checkpoint: ${entry.repository} (weights, tokenizer and pass come from it)`
                : 'No released checkpoint: only the architecture view works.',
            ]
          : []),
        architecture.kind === 'transformer'
          ? describeTransformer(architecture.config)
          : `Input: ${architecture.input}; output: ${architecture.output}\n${describeNetwork(architecture.network)}`,
      ].join('\n'),
    };
  }
  const network = networkLandmarkFor(source);
  if (network) {
    return {
      source,
      name: network.name,
      owner: null,
      kept: [],
      papers: papersFor(network.id),
      facts: [
        `${network.name} (${network.organization}, ${network.released}). Built in.`,
        `Input: ${network.input}; output: ${network.output}`,
        `Training data: ${network.trainingData}`,
        ...(network.note ? [network.note] : []),
        describeNetwork(network.network),
      ].join('\n'),
    };
  }
  const landmark = LANDMARK_MODELS.find((model) => hubSource(model.id) === source);
  if (landmark) {
    return {
      source,
      name: landmark.name,
      owner: null,
      kept: [],
      papers: papersFor(landmark.id),
      facts: [
        `${landmark.name} (${landmark.organization}, ${landmark.released}), Hugging Face repository ${landmark.id}. Built in.`,
        `Training data: ${landmark.trainingData}`,
        describeTransformer(landmark.config),
      ].join('\n'),
    };
  }
  const local = source.startsWith('hf:') ? source : await resolveLocal(source);
  const info = await inspectModel(local);
  const repo = source.startsWith('hf:') ? source.slice(3).split('@')[0]! : null;
  return {
    source: local,
    name: info.name,
    owner: null,
    kept: [],
    papers: repo ? papersFor(repo) : null,
    facts: [
      `${info.name}: ${info.tensors.length} tensors, tokenizer ${info.hasTokenizer ? 'included' : 'not included'}.`,
      info.config
        ? describeConfig(info.config)
        : 'It has no config.json; TrainLoss draws it from its tensor names and shapes.',
    ].join('\n'),
  };
}

/** A paper id, a model entry's paper, or a PDF in the project. */
async function findPdf(name: string): Promise<{ pdf: PdfSource; title: string }> {
  const ref = parsePaperKey(name.trim());
  if (ref) {
    const store = papers();
    try {
      const paper = await store.paper(ref);
      if (!(await store.readable(ref))) {
        throw new Error(
          `“${paper.title}” has no open copy TrainLoss can download${paper.identifier ? ` (${paper.identifier})` : ''}. Ask the user for the PDF and read it by its path.`,
        );
      }
      return { pdf: { kind: 'paper', ref }, title: paper.title };
    } catch (error) {
      if (!/\.pdf$/i.test(name)) throw error;
    }
  }
  if (/\.pdf$/i.test(name.trim())) {
    const path = await resolveLocal(name.trim());
    return { pdf: { kind: 'file', path }, title: path.split(/[\\/]/).pop() ?? path };
  }
  throw new Error(
    `There is no paper or PDF named ${name}. list_papers gives paper ids; a PDF in the project is named by its path.`,
  );
}

/** Checks that a source names a model TrainLoss can open. */
async function checkSource(source: string): Promise<string> {
  const custom = customIdOf(source);
  if (custom !== null) {
    if (!(await customModels().get(custom))) throw new Error(`There is no model entry ${custom}`);
    return source;
  }
  if (networkLandmarkFor(source)) return source;
  if (source.startsWith('hf:')) {
    if (!REPO_PATTERN.test(source.slice(3).split('@')[0]!)) {
      throw new Error(`Not a Hugging Face repository: ${source}`);
    }
    return source;
  }
  return resolveLocal(source);
}

const listModels: Tool = {
  name: 'list_models',
  description:
    "Lists the models TrainLoss has: the built-in landmark models from 1958 on, and the user's model entries made from papers. Each line gives the source to pass to the other model tools.",
  schema: schema({}, []),
  needsApproval: false,
  subject: '',
  async run() {
    const builtIn = [
      ...NETWORK_LANDMARKS.map((model) => ({
        released: model.released,
        line: `- ${model.name} (${model.organization}, ${model.released}): network, ${formatParameters(analyzeNetwork(model.network).total)} parameters. source: ${networkSource(model.id)}`,
      })),
      ...LANDMARK_MODELS.map((model) => ({
        released: model.released,
        line: `- ${model.name} (${model.organization}, ${model.released}): ${String(model.config['model_type'])} transformer, ${formatParameters(countParameters(specFromConfig(model.config)).total)} parameters. source: ${hubSource(model.id)}`,
      })),
    ].sort((a, b) => a.released - b.released);
    const custom = await customModels().list();
    return [
      'Built-in models, oldest first:',
      ...builtIn.map((entry) => entry.line),
      '',
      custom.length ? 'Model entries made from papers:' : 'No model entries made from papers yet.',
      ...custom.map(
        (model) => `- ${describeCustomModel(model)}. source: ${customSource(model.id)}`,
      ),
      '',
      'Any Hugging Face repository opens as hf:<owner>/<name>, and a model folder in the project by its path.',
    ].join('\n');
  },
};

const describeModel: Tool = {
  name: 'describe_model',
  description:
    "Describes a model's architecture the way TrainLoss reads it: layers, width, attention, MLP, norms, positions, vocabulary, the parameter count by part, and its config.json or layers as JSON, with the papers behind it.",
  schema: schema(
    {
      source: {
        type: 'string',
        description:
          'A source from list_models, hf:<owner>/<name>, or a model folder in the project.',
      },
    },
    ['source'],
  ),
  needsApproval: false,
  subject: 'source',
  async run(input) {
    const model = await findModel(String(input['source']));
    return [
      model.facts,
      ...(model.papers
        ? ['', 'Papers:', ...paperLines(model.papers, model.owner, model.kept)]
        : []),
    ].join('\n');
  },
};

const getView: Tool = {
  name: 'get_view',
  description:
    "Reports what is open in TrainLoss: the editor tabs, the active one, and for an open model its source, its view (architecture, weights, tokenizer or pass) and the user's changes to its architecture.",
  schema: schema({}, []),
  needsApproval: false,
  subject: '',
  run: () => askApp({ name: 'view' }),
};

const openModel: Tool = {
  name: 'open_model',
  description:
    'Opens a model in TrainLoss, or switches to it if it is open, and optionally shows one of its views. The user sees it at once.',
  schema: schema(
    {
      source: { type: 'string', description: 'A source from list_models, or hf:<owner>/<name>.' },
      view: {
        type: 'string',
        description: `One of ${MODEL_VIEW_MODES.join(', ')}. Weights and pass need the model's weights.`,
      },
    },
    ['source'],
  ),
  needsApproval: false,
  subject: 'source',
  async run(input) {
    const view = input['view'];
    if (view !== undefined && !MODEL_VIEW_MODES.includes(view as ModelViewMode)) {
      throw new Error(`view must be one of ${MODEL_VIEW_MODES.join(', ')}`);
    }
    const source = await checkSource(String(input['source']));
    return askApp({
      name: 'open-model',
      source,
      mode: (view as ModelViewMode | undefined) ?? null,
    });
  },
};

const changeArchitecture: Tool = {
  name: 'change_architecture',
  description:
    'Changes the architecture of a model in TrainLoss, as the user can in its Architecture panel: the 3D view rebuilds, the parameter count updates, and the pass and exported code use the change. The model opens if it is not open. Changes stay until reset. For a transformer, changes maps config.json keys to new values, such as {"num_hidden_layers": 6, "num_key_value_heads": 4}; null puts a key back to the model\'s own value. For a layered network, changes is {"layers": [...]} with the whole new list of layers in the format of describe_model.',
  schema: schema(
    {
      source: { type: 'string', description: 'A source from list_models or get_view.' },
      changes: { type: 'object', description: 'The changes, as described above.' },
    },
    ['source', 'changes'],
  ),
  needsApproval: true,
  subject: 'source',
  async run(input) {
    const source = await checkSource(String(input['source']));
    return askApp({
      name: 'edit-architecture',
      source,
      changes: input['changes'] as Record<string, unknown>,
    });
  },
};

const resetArchitecture: Tool = {
  name: 'reset_architecture',
  description:
    "Undoes every change to a model's architecture, and any layers or heads switched off, back to the model as published.",
  schema: schema({ source: { type: 'string', description: 'The model to reset.' } }, ['source']),
  needsApproval: true,
  subject: 'source',
  async run(input) {
    const source = await checkSource(String(input['source']));
    return askApp({ name: 'reset-architecture', source });
  },
};

const listPapers: Tool = {
  name: 'list_papers',
  description:
    'Lists the papers behind a model: the one that introduced it and the earlier work it built on, each with the id read_paper takes and whether an open copy exists. Without a source, lists every built-in paper.',
  schema: schema(
    { source: { type: 'string', description: 'A source from list_models. Optional.' } },
    [],
  ),
  needsApproval: false,
  subject: 'source',
  async run(input) {
    const source = input['source'];
    if (typeof source === 'string' && source.trim()) {
      const model = await findModel(source.trim());
      if (!model.papers) return `TrainLoss has no record of the papers behind ${model.name}.`;
      return paperLines(model.papers, model.owner, model.kept).join('\n');
    }
    return [...PAPERS.values()]
      .map(
        (paper) =>
          `- ${paper.id}: ${paper.title} (${paper.authors}, ${paper.year}; ${paperPdf(paper) ? 'open copy' : 'no open copy'})`,
      )
      .join('\n');
  },
};

const readPaper: Tool = {
  name: 'read_paper',
  description: `Reads the text of a paper, page by page, up to about ${PAPER_CHARACTERS.toLocaleString('en-US')} characters a call. Give a paper id from list_papers or the user's message, the arXiv number of any other paper, or the path of a PDF in the project. The first read of a paper downloads its open copy. Equations and tables come out as plain text, so check numbers against the surrounding prose.`,
  schema: schema(
    {
      paper: {
        type: 'string',
        description: 'A paper id, an arXiv number, or a PDF path in the project.',
      },
      first_page: { type: 'integer', description: 'The page to start from. Defaults to 1.' },
    },
    ['paper'],
  ),
  needsApproval: false,
  subject: 'paper',
  async run(input) {
    const { pdf } = await findPdf(String(input['paper']));
    const first = Math.max(1, Number(input['first_page'] ?? 1));
    return askApp(
      { name: 'pdf-text', pdf, first, maxCharacters: PAPER_CHARACTERS },
      // A first read downloads the paper.
      150_000,
    );
  },
};

const openPaper: Tool = {
  name: 'open_paper',
  description:
    "Opens a paper or a PDF in the project in TrainLoss's PDF viewer for the user to read.",
  schema: schema(
    {
      paper: {
        type: 'string',
        description: 'A paper id, an arXiv number, or a PDF path in the project.',
      },
    },
    ['paper'],
  ),
  needsApproval: false,
  subject: 'paper',
  async run(input) {
    const { pdf, title } = await findPdf(String(input['paper']));
    return askApp({ name: 'open-pdf', pdf, title }, 150_000);
  },
};

const entryFormat: Tool = {
  name: 'model_entry_format',
  description:
    'Gives the format of a model entry: every field, the transformer families and layer kinds TrainLoss can draw, examples, and the ids of the built-in papers to cite. Read it before save_model_entry.',
  schema: schema({}, []),
  needsApproval: false,
  subject: '',
  run: async () => customModelGuide(),
};

const saveEntry: Tool = {
  name: 'save_model_entry',
  description:
    'Saves a model entry made from a paper, the way TrainLoss lists its built-in models: it appears under Your models and opens in the model views. Read the paper and model_entry_format first. The entry is checked field by field, and a repository is checked against its config.json; when it does not pass, nothing is saved and the problems come back to fix. Saving with an existing id replaces that entry.',
  schema: schema(
    {
      entry: { type: 'object', description: 'The model entry, in the model_entry_format format.' },
    },
    ['entry'],
  ),
  needsApproval: true,
  subject: 'entry',
  describe: (input) => {
    const entry = input['entry'];
    if (entry && typeof entry === 'object') {
      const { name, id } = entry as Record<string, unknown>;
      if (typeof name === 'string') return name;
      if (typeof id === 'string') return id;
    }
    return '';
  },
  async run(input) {
    const checked = checkCustomModel(input['entry']);
    if (!checked.ok) {
      throw new Error(
        `The entry was not saved. Fix these and call save_model_entry again:\n- ${checked.problems.join('\n- ')}`,
      );
    }
    const { model, files } = checked;
    if (model.repository && model.architecture.kind === 'transformer') {
      await checkRepository(model.repository, model.architecture.config);
    }
    // The user's PDFs are kept first, so a saved entry never names a copy that failed.
    for (const [id, file] of Object.entries(files)) {
      await papers().keep({ kind: 'custom', model: model.id, id }, await resolveLocal(file));
    }
    // A replaced entry keeps the copies it already had for papers it still lists.
    const previous = await customModels().get(model.id);
    if (previous) {
      const listed = new Set(
        [...model.papers.introduced, ...model.papers.foundations].map((paper) => paper.id),
      );
      model.kept = [...new Set([...model.kept, ...previous.kept.filter((id) => listed.has(id))])];
    }
    const replaced = await customModels().save(model);
    await announceCustomModels();
    const source = customSource(model.id);
    const opened = await askApp({ name: 'open-model', source, mode: 'architecture' }).then(
      () => ' and is open',
      () => '',
    );
    return `${replaced ? 'Replaced' : 'Saved'} ${describeCustomModel(model)}. It is listed under Your models${opened}, as source ${source}.`;
  },
};

/**
 * Checks that a released checkpoint matches the architecture written from the paper, so
 * the view and the pass describe the same model.
 */
async function checkRepository(repository: string, config: ModelConfig): Promise<void> {
  const fix =
    'Fix the architecture to match the checkpoint where the paper agrees, or save with repository null.';
  let theirs: ModelConfig | null;
  try {
    theirs = (await inspectModel(hubSource(repository))).config;
  } catch (error) {
    throw new Error(
      `The entry was not saved: TrainLoss could not read ${repository} (${error instanceof Error ? error.message : String(error)}). Check the name, or save with repository null.`,
      { cause: error },
    );
  }
  if (!theirs) throw new Error(`The entry was not saved: ${repository} has no config.json. ${fix}`);
  let released: number;
  try {
    released = countParameters(specFromConfig(theirs)).total;
  } catch (error) {
    throw new Error(
      `The entry was not saved: TrainLoss cannot read the config.json of ${repository} (${error instanceof Error ? error.message : String(error)}). Save with repository null.`,
      { cause: error },
    );
  }
  const written = countParameters(specFromConfig(config)).total;
  if (released !== written) {
    throw new Error(
      `The entry was not saved: the config.json of ${repository} gives ${released.toLocaleString('en-US')} parameters and the entry's architecture ${written.toLocaleString('en-US')}. ${fix}`,
    );
  }
}

const deleteEntry: Tool = {
  name: 'delete_model_entry',
  description:
    'Deletes one of the model entries made from papers, with the paper copies kept for it. Built-in models cannot be deleted.',
  schema: schema({ id: { type: 'string', description: 'The entry id, as in custom:<id>.' } }, [
    'id',
  ]),
  needsApproval: true,
  subject: 'id',
  async run(input) {
    const id = String(input['id']).replace(/^custom:/, '');
    if (!(await deleteCustomModel(id))) throw new Error(`There is no model entry ${id}`);
    return `Deleted the model entry ${id}.`;
  },
};

export const APP_TOOLS: Tool[] = [
  listModels,
  describeModel,
  getView,
  openModel,
  changeArchitecture,
  resetArchitecture,
  listPapers,
  readPaper,
  openPaper,
  entryFormat,
  saveEntry,
  deleteEntry,
  ...HUB_TOOLS,
];

/** What the agent is told about these tools, in its instructions. */
export const APP_TOOLS_GUIDE = [
  'TrainLoss has its own tools besides the file tools. list_models, describe_model and get_view show the models and what is open; open_model, change_architecture and reset_architecture work the model views the way the user does; list_papers, read_paper and open_paper read the papers behind the models and any PDF in the project.',
  "When the user asks for a model entry from a paper (for a model TrainLoss does not have yet), read the whole paper with read_paper, call model_entry_format, then save_model_entry with what the paper states. If the architecture is not one TrainLoss can draw, choose the closest form and say in the entry's summary what differs. If save_model_entry reports problems, fix them and save again.",
  'Papers and PDFs the user refers to in a message are named in it; read them with read_paper before answering about them.',
  HUB_TOOLS_GUIDE,
].join('\n\n');
