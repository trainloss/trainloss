import {
  Interpreter,
  list,
  NONE,
  numberOf,
  Stopped,
  truth,
  UNKNOWN,
  type ClassValue,
  type Keywords,
  type ModuleValue,
  type Step,
  type TensorValue,
  type Value,
} from './interpret';
import type { Expression, Parameter, Statement } from './syntax';

/**
 * What the reader knows about PyTorch: the arguments and parameters of its modules, and
 * which of its functions change the data a model works on.
 */

const CONV = [
  'in_channels',
  'out_channels',
  'kernel_size',
  'stride',
  'padding',
  'dilation',
  'groups',
  'bias',
];
const CONV_TRANSPOSE = [...CONV.slice(0, 5), 'output_padding', 'groups', 'bias', 'dilation'];
const POOL = ['kernel_size', 'stride', 'padding'];
const BATCH_NORM = ['num_features', 'eps', 'momentum', 'affine'];
const RECURRENT = ['input_size', 'hidden_size', 'num_layers'];
const CELL = ['input_size', 'hidden_size', 'bias'];
const TRANSFORMER_LAYER = [
  'd_model',
  'nhead',
  'dim_feedforward',
  'dropout',
  'activation',
  'layer_norm_eps',
  'batch_first',
  'norm_first',
  'bias',
];

/** The arguments of modules and functions, in order, for calls that give them by position. */
const ARGUMENTS: Record<string, string[]> = {
  Linear: ['in_features', 'out_features', 'bias'],
  LazyLinear: ['out_features', 'bias'],
  Bilinear: ['in1_features', 'in2_features', 'out_features', 'bias'],
  Conv1d: CONV,
  Conv2d: CONV,
  Conv3d: CONV,
  LazyConv2d: CONV.slice(1),
  ConvTranspose1d: CONV_TRANSPOSE,
  ConvTranspose2d: CONV_TRANSPOSE,
  ConvTranspose3d: CONV_TRANSPOSE,
  MaxPool2d: POOL,
  AvgPool2d: POOL,
  AdaptiveAvgPool2d: ['output_size'],
  AdaptiveMaxPool2d: ['output_size'],
  BatchNorm1d: BATCH_NORM,
  BatchNorm2d: BATCH_NORM,
  BatchNorm3d: BATCH_NORM,
  SyncBatchNorm: BATCH_NORM,
  InstanceNorm1d: BATCH_NORM,
  InstanceNorm2d: BATCH_NORM,
  InstanceNorm3d: BATCH_NORM,
  LayerNorm: ['normalized_shape', 'eps', 'elementwise_affine', 'bias'],
  RMSNorm: ['normalized_shape', 'eps', 'elementwise_affine'],
  GroupNorm: ['num_groups', 'num_channels', 'eps', 'affine'],
  LocalResponseNorm: ['size', 'alpha', 'beta', 'k'],
  Embedding: ['num_embeddings', 'embedding_dim'],
  EmbeddingBag: ['num_embeddings', 'embedding_dim'],
  RNN: RECURRENT,
  LSTM: [...RECURRENT, 'bias', 'batch_first', 'dropout', 'bidirectional'],
  GRU: [...RECURRENT, 'bias', 'batch_first', 'dropout', 'bidirectional'],
  RNNCell: CELL,
  LSTMCell: CELL,
  GRUCell: CELL,
  MultiheadAttention: ['embed_dim', 'num_heads', 'dropout', 'bias'],
  TransformerEncoderLayer: TRANSFORMER_LAYER,
  TransformerDecoderLayer: TRANSFORMER_LAYER,
  TransformerEncoder: ['encoder_layer', 'num_layers', 'norm'],
  TransformerDecoder: ['decoder_layer', 'num_layers', 'norm'],
  Transformer: [
    'd_model',
    'nhead',
    'num_encoder_layers',
    'num_decoder_layers',
    ...TRANSFORMER_LAYER.slice(2),
  ],
  PReLU: ['num_parameters'],
};

/** Functions that do what a module does, after the tensor they read. */
const FUNCTIONS: Record<string, string> = {
  max_pool2d: 'MaxPool2d',
  avg_pool2d: 'AvgPool2d',
  adaptive_avg_pool2d: 'AdaptiveAvgPool2d',
  adaptive_max_pool2d: 'AdaptiveMaxPool2d',
  layer_norm: 'LayerNorm',
  rms_norm: 'RMSNorm',
  local_response_norm: 'LocalResponseNorm',
};

/** Activations, by the last part of their name in lower case. */
const ACTIVATIONS = new Set(
  'relu relu6 leaky_relu leakyrelu prelu elu selu celu silu swish mish gelu newgelu quickgelu hardswish hardsigmoid hardtanh tanh sigmoid softplus softmax softmax2d log_softmax logsoftmax logsigmoid'.split(
    ' ',
  ),
);

export const isActivation = (type: string) => ACTIVATIONS.has(type.toLowerCase());

/** Modules that leave the numbers as they are when a trained model runs, or only reorder them. */
const PASSES = /^(?:Identity|Flatten|Unflatten|Rearrange|\w*Dropout\d?d?|\w*Loss)$/;
/** Tensor methods that answer with a size or a setting. */
const ASKS = new Set(['size', 'dim', 'ndimension', 'numel', 'item', 'tolist', 'nelement']);
/** Functions that make a tensor from nothing but its sizes. */
const MAKERS = new Set(['zeros', 'ones', 'rand', 'randn', 'empty', 'full', 'eye', 'tril', 'triu']);
/** Methods that give back the module they are called on. */
const SAME = new Set(
  'to cuda cpu eval train half float double requires_grad_ apply type compile'.split(' '),
);

const isTensor = (value: Value | undefined): value is TensorValue => value?.kind === 'tensor';

function constant(shape: TensorValue['shape'] = null): TensorValue {
  return { kind: 'tensor', step: null, shape, owner: null, wave: false };
}

/** The first number of a size such as 3 or (3, 3). */
export function sizeOf(value: Value | undefined): number | null {
  return numberOf(value?.kind === 'list' ? value.items[0] : value);
}

/** The modules directly in a module, by the name PyTorch gives them. */
export function childrenOf(module: ModuleValue): [string, ModuleValue][] {
  return [...module.fields].filter(
    (entry): entry is [string, ModuleValue] => entry[1].kind === 'module',
  );
}

const product = (sizes: readonly number[]) => sizes.reduce((total, size) => total * size, 1);

/**
 * Trained values that belong to a module itself, not to those in it. Null when a size could
 * not be read, or when the module is one this reader does not know.
 */
export function ownParameters(module: ModuleValue, shared: boolean): number | null {
  const { args, type } = module;
  const own = [...module.fields.values()].filter(isTensor).filter((value) => value.owner);
  if (module.of && !args.size) {
    return own.reduce<number | null>((total, { shape }) => {
      if (total === null || !shape || shape.includes(null)) return null;
      return total + product(shape as number[]);
    }, 0);
  }
  /** The product of sizes that must all be known. */
  const all = (...names: string[]) => {
    const sizes = names.map((name) => sizeOf(args.get(name)));
    return sizes.includes(null) ? null : product(sizes as number[]);
  };
  const on = (name: string, fallback = true) => {
    const value = args.get(name);
    return value ? truth(value) !== false : fallback;
  };
  const bias = on('bias') ? 1 : 0;
  const plus = (weights: number | null, extra: number | null) =>
    weights === null || extra === null ? null : weights + extra;

  if (/^Conv(?:Transpose)?\dd$/.test(type)) {
    const kernel = args.get('kernel_size');
    const sides = Number(/\d/.exec(type)![0]);
    const area =
      kernel?.kind === 'list'
        ? kernel.items.map(numberOf)
        : Array.from({ length: sides }, () => numberOf(kernel));
    const channels = all('in_channels', 'out_channels');
    if (channels === null || area.includes(null)) return null;
    const groups = args.has('groups') ? sizeOf(args.get('groups')) : 1;
    if (!groups) return null;
    return (
      (channels / groups) * product(area as number[]) + bias * sizeOf(args.get('out_channels'))!
    );
  }
  if (/^(?:LSTM|GRU|RNN)(?:Cell)?$/.test(type)) {
    const gates = type.startsWith('LSTM') ? 4 : type.startsWith('GRU') ? 3 : 1;
    const input = sizeOf(args.get('input_size'));
    const units = sizeOf(args.get('hidden_size'));
    const layers = args.has('num_layers') ? sizeOf(args.get('num_layers')) : 1;
    if (input === null || units === null || layers === null) return null;
    const ways = on('bidirectional', false) ? 2 : 1;
    let total = 0;
    for (let layer = 0; layer < layers; layer += 1) {
      const reads = layer ? units * ways : input;
      total += ways * gates * (units * (reads + units) + 2 * bias * units);
    }
    return total;
  }
  switch (type) {
    case 'Linear': {
      const extra = bias ? all('out_features') : 0;
      return shared ? extra : plus(all('in_features', 'out_features'), extra);
    }
    case 'Bilinear':
      return plus(
        all('in1_features', 'in2_features', 'out_features'),
        bias ? all('out_features') : 0,
      );
    case 'Embedding':
    case 'EmbeddingBag':
      return all('num_embeddings', 'embedding_dim');
    case 'BatchNorm1d':
    case 'BatchNorm2d':
    case 'BatchNorm3d':
    case 'SyncBatchNorm':
      return on('affine') ? plus(all('num_features'), all('num_features')) : 0;
    case 'InstanceNorm1d':
    case 'InstanceNorm2d':
    case 'InstanceNorm3d':
      return on('affine', false) ? plus(all('num_features'), all('num_features')) : 0;
    case 'GroupNorm':
      return on('affine') ? plus(all('num_channels'), all('num_channels')) : 0;
    case 'LayerNorm':
    case 'RMSNorm': {
      if (!on('elementwise_affine')) return 0;
      const shape = args.get('normalized_shape');
      const sizes = shape?.kind === 'list' ? shape.items.map(numberOf) : [numberOf(shape)];
      if (sizes.includes(null)) return null;
      return product(sizes as number[]) * (type === 'LayerNorm' && bias ? 2 : 1);
    }
    case 'MultiheadAttention': {
      const width = all('embed_dim');
      if (width === null || args.has('kdim') || args.has('vdim')) return null;
      return 4 * width * width + 4 * width * bias;
    }
    case 'TransformerEncoderLayer':
    case 'TransformerDecoderLayer': {
      const width = all('d_model');
      const inner = args.has('dim_feedforward') ? all('dim_feedforward') : 2048;
      if (width === null || inner === null) return null;
      const attentions = type === 'TransformerDecoderLayer' ? 2 : 1;
      return (
        attentions * (4 * width * width + 4 * width * bias) +
        2 * width * inner +
        bias * (inner + width) +
        (attentions + 1) * width * (1 + bias)
      );
    }
    case 'PReLU':
      return args.has('num_parameters') ? all('num_parameters') : 1;
    default:
      return KNOWN_WITHOUT.test(type) || isActivation(type) ? 0 : null;
  }
}

/** Every module in a model, once each, with the name PyTorch gives it. */
export function namedModules(model: ModuleValue): Map<ModuleValue, string> {
  const names = new Map<ModuleValue, string>();
  const visit = (module: ModuleValue, name: string): void => {
    if (names.has(module)) return;
    names.set(module, name);
    for (const [key, child] of childrenOf(module)) visit(child, name ? `${name}.${key}` : key);
  };
  visit(model, '');
  return names;
}

/** The trained values in a model as PyTorch counts them, or null when a size is not known. */
export function totalParameters(
  model: ModuleValue,
  tied: ReadonlyMap<ModuleValue, ModuleValue>,
): number | null {
  let total = 0;
  for (const module of namedModules(model).keys()) {
    const own = ownParameters(module, tied.has(module));
    if (own === null) return null;
    total += own;
  }
  return total;
}

/** Modules without trained values of their own. */
const KNOWN_WITHOUT =
  /^(?:Sequential|ModuleList|ModuleDict|TransformerEncoder|TransformerDecoder|Transformer|Module|\w*Pool\dd|\w*Pad\dd|\w*Dropout\d?d?|\w*Loss|Identity|Flatten|Unflatten|Rearrange|LocalResponseNorm|Upsample|UpsamplingBilinear2d|UpsamplingNearest2d|PixelShuffle|PixelUnshuffle|Softmax2d|GLU|Fold|Unfold|CosineSimilarity)$/;

/** A copy with modules of its own, as copy.deepcopy and nn.TransformerEncoder make. */
function clone(module: ModuleValue): ModuleValue {
  const copy: ModuleValue = { ...module, fields: new Map() };
  for (const [name, value] of module.fields) {
    if (value.kind === 'module') copy.fields.set(name, clone(value));
    else if (isTensor(value) && value.owner) copy.fields.set(name, { ...value, owner: copy });
    else copy.fields.set(name, value);
  }
  return copy;
}

/** Follows model code, and records what a model does to its data. */
export class ModelReader extends Interpreter {
  /** Models the file makes, apart from modules that are part of another one. */
  private readonly made: ModuleValue[] = [];
  /** Output layers that use an embedding's table as their weights. */
  readonly tied = new Map<ModuleValue, ModuleValue>();
  /** The file's own classes that are modules, by name. */
  readonly classes = new Map<string, ClassValue>();
  /** Classes that are part of another model in the file. */
  private readonly parts = new Set<ClassValue>();
  /** Models with a loop of unknown length, which was followed once. */
  readonly guessed = new Set<ClassValue>();
  /** Arguments that a class needs and nothing in the file gives. */
  readonly missing = new Map<ClassValue, string[]>();
  private steps: Step[] | null = null;
  private readonly building: ClassValue[] = [];
  private readonly inside: ModuleValue[] = [];

  protected override isModuleClass(path: string): boolean {
    return /(?:^|\.)(?:\w*Module|PreTrainedModel|\w+Mixin)$/.test(path) || nnClass(path) !== null;
  }

  protected override making<T>(of: ClassValue, make: () => T): T {
    if (this.building.length) this.parts.add(of);
    this.building.push(of);
    try {
      const made = make();
      if (this.building.length === 1) this.made.push(made as ModuleValue);
      return made;
    } finally {
      this.building.pop();
    }
  }

  protected override guessLoop(): void {
    if (this.building[0]) this.guessed.add(this.building[0]);
  }

  /** Runs a file, then finds what each of its models is made with. */
  override file(program: Statement[]): void {
    super.file(program);
    for (const value of this.globals.names.values()) {
      if (value.kind === 'class' && this.libraryBase(value)) this.classes.set(value.name, value);
    }
    // A file of models often makes them only in functions such as resnet18().
    const made = new Set(this.made.map((model) => model.of));
    if ([...this.classes.values()].every((of) => made.has(of))) return;
    for (const value of [...this.globals.names.values()]) {
      if (value.kind !== 'function' || this.called.has(value.body)) continue;
      this.attempt(() => this.call(value, []));
    }
  }

  /**
   * The models of a file, by class: one that the file makes, or one made with the class's own
   * defaults. A block that other models are built from only counts when it can stand alone.
   */
  models(): Map<ClassValue, ModuleValue> {
    const found = new Map<ClassValue, ModuleValue>();
    const alone = new Set(this.made.map((model) => model.of));
    for (const of of this.classes.values()) {
      const model = this.modelOf(of);
      if (model) found.set(of, model);
      if (!this.requiredBy(of).length) alone.add(of);
    }
    for (const of of [...found.keys()]) {
      if (this.parts.has(of) && !alone.has(of)) found.delete(of);
    }
    return found;
  }

  /** Whether other models in the file are built from a class. */
  isPart(of: ClassValue): boolean {
    return this.parts.has(of);
  }

  private modelOf(of: ClassValue): ModuleValue | null {
    const made = this.made.filter((model) => model.of === of);
    const known = made.find((model) => totalParameters(model, this.tied) !== null);
    if (known) return known;
    const keywords: Keywords = new Map();
    const missing: string[] = [];
    for (const { name, type } of this.requiredBy(of)) {
      const settings = this.settingsFor(of, name, type);
      if (settings) keywords.set(name, settings);
      else missing.push(name);
    }
    this.missing.set(of, missing);
    const model = this.attempt(() => this.call(of, [], keywords));
    if (model?.kind !== 'module') return made[0] ?? null;
    return made[0] && totalParameters(model, this.tied) === null ? made[0] : model;
  }

  /** The arguments a class cannot be made without. */
  private requiredBy(of: ClassValue): Parameter[] {
    const init = this.member(of, '__init__');
    if (init?.kind !== 'function') return [];
    return init.parameters.slice(1).filter((entry) => !entry.rest && !entry.fallback);
  }

  /** The default settings for a parameter such as `config`, from the file's dataclasses. */
  private settingsFor(of: ClassValue, name: string, type: Expression | null): Value | null {
    const settings = [...this.globals.names.values()].filter(
      (value): value is ClassValue => value.kind === 'class' && value.fields !== null,
    );
    const typed = type && this.evaluate(type, this.globals);
    const chosen =
      settings.find((value) => value === typed) ??
      (/^(?:config|cfg|conf|args|params|hparams|settings)$/i.test(name)
        ? (settings.find((value) => value.name.startsWith(of.name)) ?? settings[0])
        : undefined);
    return (chosen && this.attempt(() => this.call(chosen, []))) ?? null;
  }

  private attempt<T>(work: () => T): T | null {
    try {
      return work();
    } catch (error) {
      if (error instanceof Stopped) return null;
      throw error;
    }
  }

  /**
   * Runs `forward` and gives the steps in the order they happen and those it ends with. When
   * it cannot be followed, the modules run in the order `__init__` makes them.
   */
  trace(model: ModuleValue): { steps: Step[]; ends: Step[]; followed: boolean } {
    const forward = this.method(model, 'forward');
    const parameters = forward?.parameters.slice(1).filter((entry) => !entry.rest) ?? [];
    const required = parameters.filter((entry) => !entry.fallback).length;
    const input = (): Value => ({
      ...constant(),
      step: { type: 'input', module: null, args: new Map(), reads: [], inside: null },
    });
    const run = (work: () => Value) => {
      this.steps = [];
      const ends = new Set<Step>();
      this.attempt(() => this.collect(work(), ends));
      const steps = this.steps;
      this.steps = null;
      return { steps, ends: [...ends].filter((step) => step.type !== 'input') };
    };
    if (forward || model.type !== model.of?.name) {
      const args = Array.from({ length: Math.max(1, required) }, input);
      const found = run(() => this.callModule(model, args, new Map()));
      if (found.ends.length) return { ...found, followed: true };
    }
    const inOrder = run(() =>
      childrenOf(model).reduce((value, [, child]) => {
        const next = this.call(child, [value]);
        return next.kind === 'list' ? (next.items[0] ?? value) : next;
      }, input()),
    );
    return { ...inOrder, followed: false };
  }

  private collect(value: Value, into: Set<Step>): void {
    if (isTensor(value) && value.step) into.add(value.step);
    if (value.kind === 'list') value.items.forEach((item) => this.collect(item, into));
    if (value.kind === 'dict') value.entries.forEach((item) => this.collect(item, into));
    if (value.kind === 'object') value.fields.forEach((item) => this.collect(item, into));
  }

  // --- Making modules --------------------------------------------------------------------

  protected override makeModule(
    path: string,
    args: Value[],
    keywords: Keywords,
    module: ModuleValue,
  ): ModuleValue {
    const type = path.slice(path.lastIndexOf('.') + 1);
    if (/(?:Module|PreTrainedModel|Mixin)$/.test(type)) return module;
    module.type = type;
    const order = ARGUMENTS[type] ?? [];
    args.forEach((value, index) => module.args.set(order[index] ?? `argument ${index + 1}`, value));
    keywords.forEach((value, name) => module.args.set(name, value));
    const fill = (value: Value | undefined) => {
      if (value?.kind === 'dict') {
        value.entries.forEach((item, name) => module.fields.set(String(name), item));
      } else if (value) {
        this.items(value)?.forEach((item, index) => module.fields.set(String(index), item));
      }
    };
    if (type === 'Sequential') fill(args.length === 1 && args[0]!.kind === 'dict' ? args[0] : list(args));
    if (type === 'ModuleList' || type === 'ModuleDict') fill(args[0] ?? keywords.get('modules'));
    if (type === 'TransformerEncoder' || type === 'TransformerDecoder') {
      const layer = module.args.get(order[0]!);
      const count = numberOf(module.args.get('num_layers'));
      if (layer?.kind === 'module') {
        if (count === null) this.guessLoop();
        const copies = Array.from({ length: Math.min(count ?? 1, 500) }, () => clone(layer));
        module.fields.set('layers', this.newModule('torch.nn.ModuleList', [list(copies)]));
      }
      const norm = module.args.get('norm');
      if (norm?.kind === 'module') module.fields.set('norm', norm);
    }
    if (type === 'Transformer') {
      for (const part of ['encoder', 'decoder'] as const) {
        const kind = part === 'encoder' ? 'TransformerEncoder' : 'TransformerDecoder';
        const width = module.args.get('d_model') ?? { kind: 'plain', value: 512 };
        const layer = this.newModule(`torch.nn.${kind}Layer`, [], new Map(module.args));
        layer.args.set('d_model', width);
        if (!layer.args.has('nhead')) layer.args.set('nhead', { kind: 'plain', value: 8 });
        const count = module.args.get(`num_${part}_layers`) ?? { kind: 'plain', value: 6 };
        const norm = this.newModule('torch.nn.LayerNorm', [width]);
        module.fields.set(part, this.newModule(`torch.nn.${kind}`, [layer, count, norm]));
      }
    }
    return module;
  }

  private newModule(path: string, args: Value[], keywords: Keywords = new Map()): ModuleValue {
    return this.makeModule(path, args, keywords, {
      kind: 'module',
      type: '',
      of: null,
      args: new Map(),
      fields: new Map(),
    });
  }

  protected override setAttribute(object: Value, name: string, value: Value): void {
    if (object.kind === 'module' && isTensor(value)) {
      const other = value.owner;
      if (name === 'weight' && other && other !== UNOWNED && other !== object) {
        // Tied weights: the output layer uses the embedding's table, whichever is set.
        const [output, table] = object.type === 'Embedding' ? [other, object] : [object, other];
        if (table.type === 'Embedding') this.tied.set(output, table);
        return;
      }
      if (value.owner === UNOWNED) value.owner = object;
    }
    super.setAttribute(object, name, value);
  }

  protected override otherAttribute(object: Value, name: string): Value {
    if (isTensor(object) && /^(?:T|mT|H|data|grad)$/.test(name)) return object;
    if (object.kind !== 'module') return UNKNOWN;
    if (name === 'training') return { kind: 'plain', value: false };
    if (name === 'weight' || name === 'bias') return { ...constant(), owner: object };
    return object.args.get(name) ?? UNKNOWN;
  }

  // --- What happens to the data -----------------------------------------------------------

  private step(
    type: string,
    module: ModuleValue | null,
    args: Map<string, Value>,
    inputs: readonly (Value | undefined)[],
  ): TensorValue {
    const reads = new Set<Step>();
    for (const input of inputs) if (isTensor(input) && input.step) reads.add(input.step);
    const inside = this.inside[this.inside.length - 1] ?? null;
    const step: Step = { type, module, args, reads: [...reads], inside };
    this.steps?.push(step);
    return { ...constant(), step };
  }

  /** What comes of several tensors: the one they all are, or a step that joins them. */
  private join(type: string, values: readonly Value[]): Value {
    const tensors = values
      .flatMap((value) => (value.kind === 'list' ? value.items : [value]))
      .filter(isTensor);
    const steps = new Set(tensors.map((value) => value.step).filter(Boolean));
    if (steps.size < 2) return tensors.find((value) => value.step) ?? tensors[0] ?? UNKNOWN;
    return this.step(type, null, new Map(), tensors);
  }

  protected override combine(operator: string, values: Value[]): Value {
    const [left, right] = values;
    if (!/^(?:[-+*/@~]|\/\/|\*\*|%)$/.test(operator)) return UNKNOWN;
    if (operator === '@' && left && right) return this.product([left, right]);
    if (operator !== '+') return this.join(operator === '-' ? 'add' : 'multiply', values);
    // A table added to the data, as positions are, is something the data goes through.
    const [table, data] = isTensor(left) && !left.step ? [left, right] : [right, left];
    if (isTensor(table) && !table.step && (table.owner || table.wave) && isTensor(data)) {
      const args = new Map<string, Value>();
      if (table.shape) args.set('shape', list(table.shape.map((size) => numberValue(size))));
      const given = this.step(table.wave ? 'waves' : 'Parameter', table.owner, args, []);
      return this.step('add', null, new Map(), [data, given]);
    }
    return this.join('add', values);
  }

  private product(values: Value[]): Value {
    const table = values.find((value) => isTensor(value) && value.owner?.type === 'Embedding');
    const data = values.find((value) => isTensor(value) && value.step);
    if (isTensor(table) && !table.step && data) return this.readTable(table.owner!, data);
    return this.step('product', null, new Map(), values);
  }

  /** Scores every word with an embedding's own table. */
  private readTable(table: ModuleValue, data: Value): Value {
    const output = this.newModule('torch.nn.Linear', [
      table.args.get('embedding_dim') ?? UNKNOWN,
      table.args.get('num_embeddings') ?? UNKNOWN,
      { kind: 'plain', value: false },
    ]);
    this.tied.set(output, table);
    return this.step('Linear', output, output.args, [data]);
  }

  protected override callModule(module: ModuleValue, args: Value[], keywords: Keywords): Value {
    if (!this.steps) return UNKNOWN;
    const [first = [...keywords.values()].find(isTensor) ?? UNKNOWN] = args;
    const forward = module.of && this.method(module, 'forward');
    if (forward) {
      if (isNorm(module)) return this.step(normType(module), module, normArgs(module), [first]);
      const made = [...module.fields.values()];
      const bare = !made.some((value) => value.kind === 'module' || (isTensor(value) && value.owner));
      if (bare && isActivation(module.type)) return this.step(module.type, null, new Map(), [first]);
      this.inside.push(module);
      try {
        return this.call(forward, args, keywords);
      } finally {
        this.inside.pop();
      }
    }
    if (PASSES.test(module.type)) return first;
    switch (module.type) {
      case 'Sequential':
        return childrenOf(module).reduce((value, [, child]) => this.call(child, [value]), first);
      case 'TransformerEncoder':
      case 'TransformerDecoder': {
        const layers = module.fields.get('layers');
        const norm = module.fields.get('norm');
        let value = first;
        if (layers?.kind === 'module') {
          for (const [, layer] of childrenOf(layers)) {
            value = this.callModule(layer, [value, ...args.slice(1)], keywords);
          }
        }
        return norm?.kind === 'module' ? this.call(norm, [value]) : value;
      }
      case 'Transformer': {
        const memory = this.call(module.fields.get('encoder') ?? UNKNOWN, [first]);
        return this.call(module.fields.get('decoder') ?? UNKNOWN, [args[1] ?? first, memory]);
      }
      case 'TransformerDecoderLayer':
      case 'LSTM':
      case 'GRU':
      case 'RNN': {
        const out = this.step(module.type, module, module.args, [first]);
        // The encoder a decoder attends to, or the state it starts from.
        const also = new Set<Step>();
        this.collect(args[1] ?? keywords.get('memory') ?? keywords.get('hx') ?? UNKNOWN, also);
        const source = [...also].find((step) => step.type !== 'input');
        if (source) out.step!.after = source;
        if (module.type === 'TransformerDecoderLayer') return out;
        return list([out, module.type === 'LSTM' ? list([out, out]) : out]);
      }
      case 'LSTMCell': {
        const out = this.step(module.type, module, module.args, [first]);
        return list([out, out]);
      }
      case 'MultiheadAttention': {
        const out = this.step(module.type, module, module.args, [first]);
        const [, keys] = args;
        if (isTensor(keys) && keys.step && keys.step !== out.step!.reads[0]) {
          out.step!.after = keys.step;
        }
        return list([out, UNKNOWN]);
      }
      default:
        return this.step(module.type, module, module.args, args.length ? args : [first]);
    }
  }

  /** A function on tensors, or a tensor's method with the tensor as the first argument. */
  private tensorFunction(name: string, args: Value[], keywords: Keywords): Value {
    const [first, second] = args;
    if (ASKS.has(name)) return UNKNOWN;
    const plainName = name.replace(/_$/, '');
    if (isActivation(plainName)) return this.step(plainName, null, keywords, [first]);
    const module = FUNCTIONS[plainName];
    if (module) {
      const given = new Map(keywords);
      const order = ARGUMENTS[module]!;
      args.slice(1).forEach((value, index) => given.set(order[index] ?? `${index}`, value));
      const owned = args.find((value) => isTensor(value) && value.owner && !value.step);
      const owner = isTensor(owned) ? owned.owner : null;
      return this.step(module, owner, given, [first]);
    }
    switch (plainName) {
      case 'scaled_dot_product_attention':
        return this.step('attention', null, keywords, args);
      case 'matmul':
      case 'bmm':
      case 'mm':
        return this.product(args);
      case 'einsum': {
        const values = args.slice(1).flatMap((value) => this.items(value) ?? [value]);
        return this.product(values);
      }
      case 'linear': {
        const table = isTensor(second) ? second.owner : null;
        if (table?.type === 'Embedding' && first) return this.readTable(table, first);
        return this.step('linear', table, new Map(), [first]);
      }
      case 'mean':
      case 'amax': {
        // Averaging over the height and the width leaves one value for each map.
        const over = keywords.get('dim') ?? keywords.get('axis') ?? second;
        const numbers = args.slice(1).map(numberOf).filter((value) => value !== null);
        const both = over?.kind === 'list' ? over.items.length === 2 : numbers.length === 2;
        return both && first ? this.step('AdaptiveAvgPool2d', null, new Map(), [first]) : (first ?? UNKNOWN);
      }
      case 'add':
        return this.combine('+', args.slice(0, 2));
      case 'sub':
        return this.combine('-', args.slice(0, 2));
      case 'mul':
      case 'multiply':
        return this.combine('*', args.slice(0, 2));
      default:
        return this.join('join', args);
    }
  }

  protected override callOther(
    object: Value,
    name: string,
    args: Value[],
    keywords: Keywords,
  ): Value {
    if (isTensor(object)) {
      if (name === '__getitem__' || name === '__call__') return object;
      return this.tensorFunction(name, [object, ...args], keywords);
    }
    if (object.kind === 'module') {
      const value = this.moduleMethod(object, name, args);
      if (value) return value;
      // A part of the model that comes from somewhere this reader cannot look.
      const own = object.fields.get(name);
      if (own && this.steps && args.some(isTensor)) {
        const from = own.kind === 'unknown' ? own.from : undefined;
        return this.step(from ?? 'unknown', null, new Map([['field', wordValue(name)]]), args);
      }
    }
    return this.steps ? this.join('join', [...args, ...keywords.values()]) : UNKNOWN;
  }

  private moduleMethod(module: ModuleValue, name: string, args: Value[]): Value | null {
    const [first, second] = args;
    const { fields } = module;
    if (SAME.has(name)) return module;
    switch (name) {
      case 'append':
        if (first) fields.set(String(fields.size), first);
        return module;
      case 'extend':
        for (const item of (first && this.items(first)) ?? []) fields.set(String(fields.size), item);
        return module;
      case 'add_module':
      case 'register_module':
      case 'register_parameter':
      case 'register_buffer':
        if (first?.kind === 'plain' && second) this.setAttribute(module, String(first.value), second);
        return NONE;
      case 'values':
      case 'children':
        return list([...fields.values()].filter((value) => value.kind === 'module'));
      case 'keys':
        return list([...fields.keys()].map(wordValue));
      case 'items':
      case 'named_children':
        return list(childrenOf(module).map(([key, value]) => list([wordValue(key), value])));
      case 'parameters':
      case 'named_parameters':
      case 'modules':
      case 'named_modules':
      case 'buffers':
        return list([]);
      default:
        return null;
    }
  }

  protected override callLibrary(given: string, args: Value[], keywords: Keywords): Value {
    const path = fullPath(given);
    const name = path.slice(path.lastIndexOf('.') + 1);
    const [first, second] = args;
    if (nnClass(path) && first?.kind === 'module' && /Parallel$/.test(name)) return first;
    if (nnClass(path)) return this.newModule(path, args, keywords);
    if (path.endsWith('nn.Parameter') || path.endsWith('nn.parameter.Parameter')) {
      return { ...(isTensor(first) ? first : constant()), owner: UNOWNED };
    }
    if (/^torch\.nn\.init\./.test(path)) return NONE;
    if (name === 'deepcopy' && first?.kind === 'module') return clone(first);
    if (name === 'checkpoint' && first) return this.call(first, args.slice(1), keywords);
    if (/(?:_norm|\.compile|\.prune\.\w+)$/.test(path) && first?.kind === 'module') return first;
    if (/^torch\.\w+$/.test(path)) {
      if (MAKERS.has(name)) {
        const sizes = first?.kind === 'list' ? first.items : args;
        return isTensor(first) ? first : constant(sizes.map(numberOf));
      }
      if (name === 'arange' || name === 'linspace' || name === 'tensor') return constant([null]);
      if (name === 'sin' || name === 'cos') {
        return { ...(isTensor(first) ? first : constant()), wave: true };
      }
      if (name === 'cat' || name === 'concat' || name === 'stack') {
        return this.join('join', first ? [first] : []);
      }
    }
    const tensors = args.some((arg) => isTensor(arg) || (arg.kind === 'list' && arg.items.some(isTensor)));
    if (/^torch\./.test(path) && tensors) return this.tensorFunction(name, args, keywords);
    const known = super.callLibrary(path, args, keywords);
    if (known.kind !== 'unknown') return known;
    if (tensors) return this.join('join', [first ?? UNKNOWN, second ?? UNKNOWN, ...args.slice(2)]);
    return { kind: 'unknown', from: path };
  }
}

/** Marks a parameter that no module has yet. */
const UNOWNED: ModuleValue = {
  kind: 'module',
  type: 'Parameter',
  of: null,
  args: new Map(),
  fields: new Map(),
};

const wordValue = (value: string): Value => ({ kind: 'plain', value });
const numberValue = (value: number | null): Value =>
  value === null ? UNKNOWN : { kind: 'plain', value };

/** The full path of names that notebooks use without their import being in sight. */
function fullPath(path: string): string {
  return path
    .replace(/^builtins\.nn\b/, 'torch.nn')
    .replace(/^builtins\.F\b/, 'torch.nn.functional')
    .replace(/^builtins\.torch\b/, 'torch')
    .replace(/^builtins\.(?=[A-Z])/, (start, at, whole: string) =>
      ARGUMENTS[whole.slice(start.length)] ? 'torch.nn.' : start,
    );
}

/** The name of one of PyTorch's module classes, or null for anything else. */
function nnClass(given: string): string | null {
  const path = fullPath(given);
  const match = /^torch\.nn\.(?:modules\.(?:\w+\.)?)?([A-Z]\w*)$/.exec(path);
  if (match) return match[1] === 'Parameter' ? null : match[1]!;
  return /(?:^|\.)Rearrange$/.test(path) ? 'Rearrange' : null;
}

/** A normalization written by hand: a module named for it that only holds vectors. */
function isNorm(module: ModuleValue): boolean {
  if (!/norm/i.test(module.type)) return false;
  const values = [...module.fields.values()];
  const own = values.filter((value) => isTensor(value) && value.owner) as TensorValue[];
  return (
    own.length > 0 &&
    own.length <= 2 &&
    !values.some((value) => value.kind === 'module') &&
    own.every((value) => value.shape?.length === 1)
  );
}

const normType = (module: ModuleValue) => (/rms/i.test(module.type) ? 'RMSNorm' : 'LayerNorm');

function normArgs(module: ModuleValue): Map<string, Value> {
  const own = [...module.fields.values()].find((value) => isTensor(value) && value.owner);
  const size = isTensor(own) ? (own.shape?.[0] ?? null) : null;
  return new Map([['normalized_shape', numberValue(size)]]);
}
