import type { Activation, NetworkLayer, TransformerStack } from '../network';
import { numberOf, truth, type ModuleValue, type Step } from './interpret';
import {
  isActivation,
  namedModules,
  ownParameters,
  sizeOf,
  totalParameters,
  type ModelReader,
} from './torch';

/**
 * Turns the steps of a model into the layers of a network. A network is one line of layers,
 * so this follows the longest way through the model and says in words what is not on it.
 */

export interface ReadNetwork {
  layers: NetworkLayer[];
  /** Input values or maps each layer reads, as the code states them. */
  expects: Map<NetworkLayer, number>;
  notes: string[];
  /** Trained values in the whole model, as PyTorch counts them. */
  parameters: number | null;
  /** The share of the model that the layers stand for, from 0 to 1. */
  drawn: number;
}

/** What each activation is drawn as, and which of them it really is. */
const ACTIVATIONS: Record<string, Activation> = {
  relu: 'relu',
  relu6: 'relu',
  leakyrelu: 'relu',
  prelu: 'relu',
  elu: 'relu',
  selu: 'relu',
  celu: 'relu',
  softplus: 'relu',
  silu: 'gelu',
  swish: 'gelu',
  mish: 'gelu',
  hardswish: 'gelu',
  gelu: 'gelu',
  newgelu: 'gelu',
  quickgelu: 'gelu',
  tanh: 'tanh',
  hardtanh: 'tanh',
  sigmoid: 'sigmoid',
  hardsigmoid: 'sigmoid',
  logsigmoid: 'sigmoid',
  softmax: 'softmax',
  softmax2d: 'softmax',
  logsoftmax: 'softmax',
};
/** Names people use, for those that are written another way in code. */
const WORDS: Record<string, string> = {
  relu: 'ReLU',
  relu6: 'ReLU6',
  leakyrelu: 'LeakyReLU',
  prelu: 'PReLU',
  elu: 'ELU',
  selu: 'SELU',
  celu: 'CELU',
  silu: 'SiLU',
  swish: 'SiLU',
  gelu: 'GELU',
  newgelu: 'GELU',
  quickgelu: 'GELU',
  hardswish: 'Hardswish',
};
const EXACT = new Set(
  'relu gelu newgelu quickgelu tanh sigmoid softmax softmax2d logsoftmax'.split(' '),
);
const activationKey = (type: string) => type.toLowerCase().replaceAll('_', '');
const activationWord = (type: string) => WORDS[activationKey(type)] ?? type;

const MAPS = /^(?:(?:Lazy)?Conv2d|ConvTranspose2d|(?:Max|Avg)Pool2d|BatchNorm2d|LocalResponseNorm)$/;
const GLOBAL_POOL = /^Adaptive(?:Avg|Max)Pool2d$/;
const VALUES =
  /^(?:(?:Lazy)?Linear|Embedding|LSTM|GRU|RNN|BatchNorm1d|MultiheadAttention|Transformer\w+Layer)$/;
const NORM = /^(?:LayerNorm|RMSNorm)$/;
/** Types that become a layer of their own. */
const DRAWN =
  /^(?:(?:Lazy)?Conv2d|(?:Lazy)?Linear|(?:Max|Avg)Pool2d|Adaptive(?:Avg|Max)Pool2d|BatchNorm[12]d|LayerNorm|RMSNorm|LocalResponseNorm|Embedding|LSTM|GRU|RNN)$/;
/** Steps that only bring data together or reorder it. */
const JOINS = /^(?:input|add|multiply|join|product|attention|Parameter|waves)$/;

export const count = (value: number) => value.toLocaleString('en-US');

/** "a", "a and b", "a, b and c" or "a, b, c and 5 more". */
export function phrase(names: readonly string[], most = 4): string {
  const shown = names.length > most ? names.slice(0, most - 1) : [...names];
  if (names.length > most) shown.push(`${names.length - most + 1} more`);
  const last = shown.pop() ?? '';
  return shown.length ? `${shown.join(', ')} and ${last}` : last;
}

// --- The way through the model ---------------------------------------------------------------

type Form = 'maps' | 'values';
const FORMS: readonly Form[] = ['maps', 'values'];

interface Way {
  score: number;
  /** The step before, and what it gives. */
  from: { step: Step; form: Form } | null;
}

const needs = (type: string): Form | null =>
  MAPS.test(type) || GLOBAL_POOL.test(type) ? 'maps' : null;
const gives = (type: string): Form | null =>
  MAPS.test(type) ? 'maps' : GLOBAL_POOL.test(type) || VALUES.test(type) ? 'values' : null;

/** An embedding of the places in a sequence, not of its words. */
const isPositions = (step: Step) =>
  step.type === 'Parameter' ||
  step.type === 'waves' ||
  (step.type === 'Embedding' && step.reads.every((read) => read.type !== 'input'));

/**
 * The longest way from the input to `end`. A convolution can only follow feature maps, which
 * keeps the way out of side branches such as those that weigh the maps of a block.
 */
function wayTo(steps: readonly Step[], ends: readonly Step[], strict = true): Step[] {
  const ways = new Map<Step, Partial<Record<Form, Way>>>();
  const waysOf = (step: Step) => {
    if (step.type !== 'input') return ways.get(step) ?? {};
    const start: Way = { score: 0, from: null };
    return { maps: start, values: start };
  };
  for (const step of steps) {
    const own: Partial<Record<Form, Way>> = {};
    ways.set(step, own);
    const weight = DRAWN.test(step.type) || VALUES.test(step.type) ? 1 : 0;
    const need = strict ? needs(step.type) : null;
    const offer = (form: Form, way: Way) => {
      if (!own[form] || way.score > own[form].score) own[form] = way;
    };
    // Attention scores belong to the words that ask, which come first.
    const asks = step.type === 'product' || step.type === 'attention';
    const reads = asks ? step.reads.slice(0, 1) : step.reads;
    if (!reads.length) offer('values', { score: isPositions(step) ? 0 : weight, from: null });
    for (const read of reads) {
      for (const form of FORMS) {
        const way = waysOf(read)[form];
        if (!way || (need && need !== form)) continue;
        offer(gives(step.type) ?? form, {
          score: way.score + weight,
          from: { step: read, form },
        });
      }
    }
  }
  let best: { step: Step; form: Form; score: number } | null = null;
  for (const end of ends) {
    for (const form of FORMS) {
      const way = waysOf(end)[form];
      if (way && (!best || way.score > best.score)) best = { step: end, form, score: way.score };
    }
  }
  if (!best) return strict ? wayTo(steps, ends, false) : [];
  const path: Step[] = [];
  for (let at: Way['from'] = best; at; at = waysOf(at.step)[at.form]!.from) {
    if (at.step.type !== 'input') path.unshift(at.step);
  }
  return path;
}

// --- Transformer layers -----------------------------------------------------------------------

/** A transformer layer found among the steps. */
interface Block {
  kind: 'block';
  norm: 'pre' | 'post';
  width: number | null;
  heads: number | null;
  ffn: number | null;
  /** The encoder it attends to. */
  memory: Step | null;
  steps: Step[];
  differs: Difference[];
}

/** How a part of a transformer layer differs from the one that is drawn, in words. */
type Difference = [part: string, how: string];

interface Part {
  next: number;
  differs: Difference[];
}

const ATTENTION = 'the attention';
const FEED_FORWARD = 'the feed-forward layer';

function otherActivation(type: string): Difference[] {
  const word = activationWord(type);
  return word === 'ReLU' ? [] : [[FEED_FORWARD, `uses ${word} instead of ReLU`]];
}

/** "the attention has no biases; the feed-forward layer uses GELU and has a gate" */
function inWords(differs: readonly Difference[]): string {
  const parts = new Map<string, Set<string>>();
  for (const [part, how] of differs) parts.set(part, (parts.get(part) ?? new Set()).add(how));
  return [...parts].map(([part, how]) => `${part} ${phrase([...how], 9)}`).join('; ');
}

const linear = (step: Step | undefined) => (step?.type === 'Linear' ? step : null);
const hasBias = (step: Step) => {
  const bias = step.args.get('bias');
  return !bias || truth(bias) !== false;
};

function headsOf(step: Step): number | null {
  for (const [name, value] of step.inside?.fields ?? []) {
    if (/^(?:n|num|nb|n_local|num_attention|n_attention)?_?heads?$|^h$/i.test(name)) {
      const heads = numberOf(value);
      if (heads !== null) return heads;
    }
  }
  return null;
}

function attentionAt(
  path: readonly Step[],
  at: number,
): (Part & { width: number | null; heads: number | null; memory: Step | null }) | null {
  const first = path[at];
  if (first?.type === 'MultiheadAttention') {
    return {
      next: at + 1,
      width: sizeOf(first.args.get('embed_dim')),
      heads: sizeOf(first.args.get('num_heads')),
      memory: first.after ?? null,
      differs: hasBias(first) ? [] : [[ATTENTION, 'has no biases']],
    };
  }
  if (!linear(first)) return null;
  let last = at + 1;
  // Hand-written attention: scores from queries and keys, softmax, then the values.
  if (path[last]?.type === 'product') {
    if (!/^(?:log_?)?softmax$/i.test(path[last + 1]?.type ?? '')) return null;
    if (path[last + 2]?.type !== 'product') return null;
    last += 2;
  } else if (path[last]?.type !== 'attention') return null;
  let heads = headsOf(path[last]!);
  // One module for each head, side by side.
  if (path[last + 1]?.type === 'join') {
    last += 1;
    heads = path[last]!.reads.length;
  }
  const output = linear(path[last + 1]);
  if (!output) return null;
  const projections = new Set<Step>();
  const seen = new Set<Step>();
  const collect = (step: Step): void => {
    if (seen.has(step)) return;
    seen.add(step);
    for (const read of step.reads) {
      if (linear(read)) projections.add(read);
      else if (read.type !== 'input' && !NORM.test(read.type)) collect(read);
    }
  };
  collect(path[last]!);
  const source = first!.reads[0];
  const others = new Set([...projections].map((step) => step.reads[0]).filter((s) => s !== source));
  if (others.size > 1) return null;
  const width = sizeOf(output.args.get('out_features'));
  const inner = [...projections].reduce<number | null>((total, step) => {
    const size = sizeOf(step.args.get('out_features'));
    return total === null || size === null ? null : total + size;
  }, 0);
  const differs: Difference[] = [];
  if (![...projections].every(hasBias)) {
    const where = hasBias(output) ? ' in its queries, keys and values' : '';
    differs.push([ATTENTION, `has no biases${where}`]);
  }
  if (width !== null && inner !== null && inner !== 3 * width) {
    differs.push([ATTENTION, 'has queries, keys and values of another size']);
  }
  return { next: last + 2, width, heads, memory: [...others][0] ?? null, differs };
}

function feedForwardAt(path: readonly Step[], at: number): (Part & { ffn: number | null }) | null {
  const inner = linear(path[at]);
  if (!inner) return null;
  const differs: Difference[] = [];
  let next = at + 1;
  const activation = path[next];
  if (activation && isActivation(activation.type)) {
    differs.push(...otherActivation(activation.type));
    next += 1;
  } else differs.push([FEED_FORWARD, 'has no activation']);
  if (path[next]?.type === 'multiply') {
    differs.push([FEED_FORWARD, 'has a gate']);
    next += 1;
  }
  const output = linear(path[next]);
  if (!output) return null;
  if (!hasBias(inner) && !hasBias(output)) differs.push([FEED_FORWARD, 'has no biases']);
  return { next: next + 1, ffn: sizeOf(inner.args.get('out_features')), differs };
}

/** The transformer layer that starts at `at`, or null. */
function blockAt(path: readonly Step[], at: number): { block: Block; next: number } | null {
  const first = path[at]!;
  if (/^Transformer\w+Layer$/.test(first.type)) {
    const { args } = first;
    const activation = args.get('activation');
    const used =
      activation?.kind === 'plain'
        ? String(activation.value)
        : activation?.kind === 'library'
          ? activation.path.slice(activation.path.lastIndexOf('.') + 1)
          : activation?.kind === 'module'
            ? activation.type
            : 'relu';
    const differs = otherActivation(used);
    if (!hasBias(first)) differs.push(['every part', 'has no biases']);
    const before = args.get('norm_first');
    return {
      next: at + 1,
      block: {
        kind: 'block',
        norm: before && truth(before) ? 'pre' : 'post',
        width: sizeOf(args.get('d_model')),
        heads: sizeOf(args.get('nhead')),
        ffn: args.has('dim_feedforward') ? sizeOf(args.get('dim_feedforward')) : 2048,
        memory: first.type === 'TransformerDecoderLayer' ? (first.after ?? null) : null,
        steps: [first],
        differs,
      },
    };
  }
  const pre = NORM.test(first.type);
  const differs: Difference[] = [];
  let next = at;
  let sublayers = 0;
  let width: number | null = null;
  let heads: number | null = null;
  let memory: Step | null = null;
  for (;;) {
    if (pre) {
      if (!NORM.test(path[next]?.type ?? '')) return null;
      next += 1;
    }
    const attention: ReturnType<typeof attentionAt> = attentionAt(path, next);
    const feed = attention ? null : feedForwardAt(path, next);
    const part = attention ?? feed;
    if (!part || (feed && !sublayers) || (attention && sublayers === 2)) return null;
    next = part.next;
    differs.push(...part.differs);
    // A layer without its shortcuts is another kind of layer.
    if (path[next]?.type !== 'add') return null;
    next += 1;
    if (!pre) {
      if (!NORM.test(path[next]?.type ?? '')) return null;
      next += 1;
    }
    if (feed) {
      const steps = path.slice(at, next);
      if (steps.some((step) => step.type === 'RMSNorm')) {
        differs.push(['the norms', 'are RMSNorm instead of LayerNorm']);
      }
      return {
        next,
        block: {
          kind: 'block',
          norm: pre ? 'pre' : 'post',
          width,
          heads,
          ffn: feed.ffn,
          memory,
          steps,
          differs,
        },
      };
    }
    if (attention) {
      if (sublayers && !attention.memory) return null;
      if (!sublayers && attention.memory) return null;
      width ??= attention.width;
      heads ??= attention.heads;
      memory ??= attention.memory;
      sublayers += 1;
    }
  }
}

/** The way through the model with its transformer layers put together. */
function withBlocks(path: readonly Step[]): (Step | Block)[] {
  const out: (Step | Block)[] = [];
  for (let at = 0; at < path.length;) {
    const found = blockAt(path, at);
    if (found && found.block.width !== null && found.block.ffn !== null) {
      out.push(found.block);
      at = found.next;
    } else {
      out.push(path[at]!);
      at += 1;
    }
  }
  return out;
}

const isBlock = (item: Step | Block | undefined): item is Block =>
  item !== undefined && 'kind' in item;

const sameBlock = (a: Block, b: Block) =>
  a.norm === b.norm &&
  a.width === b.width &&
  a.heads === b.heads &&
  a.ffn === b.ffn &&
  a.memory === b.memory;

// --- Layers -----------------------------------------------------------------------------------

class NetworkBuilder {
  readonly layers: NetworkLayer[] = [];
  readonly expects = new Map<NetworkLayer, number>();
  private readonly notes: string[] = [];
  private readonly names: Map<ModuleValue, string>;
  /** Modules that a layer stands for. */
  private readonly drawn = new Set<ModuleValue>();
  /** Modules that a note already tells about. */
  private readonly explained = new Set<ModuleValue>();
  private readonly layerOf = new Map<Step, NetworkLayer>();
  private readonly order = new Map<Step, number>();
  /** Layers that also read an earlier one, which a line of layers cannot show. */
  private readonly alsoReads: string[] = [];
  private readonly unread: string[] = [];
  private readonly passed = new Map<string, string[]>();
  private readonly asOther = new Map<string, string>();
  private shortcuts = 0;

  constructor(
    private readonly reader: ModelReader,
    private readonly model: ModuleValue,
    private readonly steps: readonly Step[],
    /** Whether the code masks later words, which makes a stack a decoder. */
    private readonly causal: boolean,
  ) {
    this.names = namedModules(model);
    steps.forEach((step, index) => this.order.set(step, index));
  }

  build(ends: readonly Step[]): ReadNetwork {
    this.follow(wayTo(this.steps, ends));
    this.explain();
    return {
      layers: this.layers,
      expects: this.expects,
      notes: this.notes,
      parameters: totalParameters(this.model, this.reader.tied),
      drawn: this.share(),
    };
  }

  /** How much of the model is drawn: by trained values, or by modules if some are unknown. */
  private share(): number {
    const sizes = [...this.names.keys()].map((module) => {
      const own = ownParameters(module, this.reader.tied.has(module));
      return { own, drawn: this.drawn.has(module) };
    });
    const known = sizes.every(({ own }) => own !== null);
    let all = 0;
    let drawn = 0;
    for (const entry of sizes) {
      const weight = known ? entry.own! : entry.own === 0 ? 0 : 1;
      all += weight;
      if (entry.drawn) drawn += weight;
    }
    return all ? drawn / all : 1;
  }

  private nameOf(module: ModuleValue | null): string {
    return (module && this.names.get(module)) || '';
  }

  /** Adds the layers on a way through the model, after those of the encoder it needs. */
  private follow(path: readonly Step[]): void {
    const items = withBlocks(path);
    for (const item of items) {
      const source = isBlock(item) ? item.memory : (item.after ?? null);
      if (!source || this.layerOf.has(source) || path.includes(source)) continue;
      const before = wayTo(this.steps, [source]);
      // An encoder that shares its start with the decoder is on the way already.
      if (!before.some((step) => path.includes(step))) this.follow(before);
    }
    let joined = false;
    for (let at = 0; at < items.length; at += 1) {
      const item = items[at]!;
      if (isBlock(item)) {
        at = this.stack(items, at);
        joined = false;
        continue;
      }
      if (item.type === 'join') joined = true;
      if (item.type === 'add') this.add(item, path);
      if (JOINS.test(item.type)) continue;
      if (isActivation(item.type)) {
        this.activate(item, path);
        continue;
      }
      const layer = this.layer(item);
      if (!layer) continue;
      this.layers.push(layer);
      this.layerOf.set(item, layer);
      if (item.module) this.drawn.add(item.module);
      if (joined) {
        this.expects.delete(layer);
        this.alsoReads.push(layer.name);
      }
      joined = false;
    }
  }

  /** Transformer layers in a row become one stack. Gives the index of the last item used. */
  private stack(items: readonly (Step | Block)[], at: number): number {
    const first = items[at] as Block;
    const blocks = [first];
    while (isBlock(items[at + 1]) && sameBlock(first, items[at + 1] as Block)) {
      blocks.push(items[at + 1] as Block);
      at += 1;
    }
    const steps = blocks.flatMap((block) => block.steps);
    for (const step of this.within(steps)) if (step.module) this.drawn.add(step.module);
    const differs = blocks.flatMap((block) => block.differs);
    const named = steps.map((step) => this.nameOf(step.module)).filter(Boolean);
    if (first.norm === 'pre') {
      const after = items[at + 1];
      if (after && !isBlock(after) && NORM.test(after.type)) {
        if (after.module) this.drawn.add(after.module);
        at += 1;
      } else differs.push(['the last layer', 'has no norm after it']);
    }
    if (first.heads === null) differs.push([ATTENTION, 'has a number of heads that could not be read']);
    const memory = first.memory && this.nearest(first.memory);
    const layer: TransformerStack = {
      kind: 'transformer',
      name: commonName(named[0] ?? '', named[named.length - 1] ?? '', blocks.length > 1),
      role: first.memory || this.causal ? 'decoder' : 'encoder',
      layers: blocks.length,
      heads: first.heads ?? 1,
      ffn: first.ffn!,
      norm: first.norm,
    };
    if (memory?.kind === 'transformer') {
      layer.attends = memory.name;
      memory.role = 'encoder';
    }
    this.layers.push(layer);
    for (const step of steps) this.layerOf.set(step, layer);
    if (differs.length) {
      this.notes.push(
        `${layer.name} is drawn as standard transformer layers. In the code, ${inWords(differs)}.`,
      );
    }
    return at;
  }

  /** The steps of a transformer layer, with those beside the way through it. */
  private within(steps: readonly Step[]): Set<Step> {
    const start = Math.min(...steps.map((step) => this.order.get(step)!));
    const found = new Set<Step>();
    const visit = (step: Step): void => {
      if (found.has(step) || (this.order.get(step) ?? -1) < start) return;
      found.add(step);
      step.reads.forEach(visit);
    };
    steps.forEach(visit);
    return found;
  }

  /** The layer that a step's data last went through. */
  private nearest(step: Step): NetworkLayer | null {
    for (let at: Step | undefined = step; at; at = at.reads[0]) {
      const layer = this.layerOf.get(at);
      if (layer) return layer;
    }
    return null;
  }

  /** Two things added: positions join their embedding, and anything else is a shortcut. */
  private add(step: Step, path: readonly Step[]): void {
    const last = this.layers[this.layers.length - 1];
    const others = step.reads.filter((read) => !path.includes(read));
    for (const other of others) {
      if (last?.kind !== 'embedding' || last.positions || !isPositions(other)) continue;
      const shape = other.args.get('shape');
      const length =
        other.type === 'Embedding'
          ? sizeOf(other.args.get('num_embeddings'))
          : shape?.kind === 'list' && shape.items.length > 1
            ? numberOf(shape.items[shape.items.length - 2])
            : null;
      if (other.type === 'waves') last.positions = { kind: 'sinusoidal' };
      else if (length) last.positions = { kind: 'learned', length };
      else continue;
      if (other.module) this.drawn.add(other.module);
      return;
    }
    const shortcut = step.reads.length > 1 && others.every((other) => !isPositions(other));
    if (shortcut) this.shortcuts += 1;
  }

  private activate(step: Step, path: readonly Step[]): void {
    const key = activationKey(step.type);
    const activation = ACTIVATIONS[key];
    if (step.module) this.drawn.add(step.module);
    if (!activation) return;
    let before: Step | undefined = step.reads.find((read) => path.includes(read));
    while (before && JOINS.test(before.type)) {
      before = before.reads.find((read) => path.includes(read));
    }
    const layer = before && this.layerOf.get(before);
    if (!layer || layer !== this.layers[this.layers.length - 1]) return;
    if (
      layer.kind === 'conv' ||
      layer.kind === 'dense' ||
      layer.kind === 'pool' ||
      layer.kind === 'norm'
    ) {
      layer.activation = activation;
      if (!EXACT.has(key)) this.asOther.set(activationWord(step.type), activationWord(activation));
    }
  }

  private layer(step: Step): NetworkLayer | null {
    const { type, args, module } = step;
    const kind = type.replace(/^Lazy/, '');
    const own = this.nameOf(module);
    const at = this.layers.length;
    const size = (name: string) => sizeOf(args.get(name));
    const unread = () => {
      this.unread.push(own || type);
      if (module) this.explained.add(module);
      return null;
    };
    switch (kind) {
      case 'Conv2d': {
        const filters = size('out_channels');
        const kernel = size('kernel_size');
        if (filters === null || kernel === null) return unread();
        const layer: NetworkLayer = { kind: 'conv', name: own, filters, kernel };
        const stride = size('stride');
        if (stride && stride !== 1) layer.stride = stride;
        const padding = args.get('padding');
        const same = padding?.kind === 'plain' && padding.value === 'same';
        const pad = same ? Math.floor(kernel / 2) : sizeOf(padding);
        if (pad) layer.padding = pad;
        const groups = size('groups');
        if (groups && groups !== 1) layer.groups = groups;
        if (!hasBias(step)) layer.bias = 'none';
        const inputs = size('in_channels');
        if (inputs !== null) this.expects.set(layer, inputs);
        const sides = args.get('kernel_size');
        if (sides?.kind === 'list' && numberOf(sides.items[1]) !== kernel) {
          this.notes.push(
            `${own} has a ${kernel} × ${numberOf(sides.items[1]) ?? '?'} window; it is drawn as ${kernel} × ${kernel}.`,
          );
        }
        if ((size('dilation') ?? 1) !== 1) {
          this.notes.push(`${own} is dilated; it is drawn without the gaps.`);
        }
        return layer;
      }
      case 'Linear': {
        const units = size('out_features');
        if (units === null) return unread();
        const layer: NetworkLayer = { kind: 'dense', name: own, units };
        if (!hasBias(step)) layer.bias = false;
        const inputs = size('in_features');
        if (inputs !== null) this.expects.set(layer, inputs);
        const table = module && this.reader.tied.get(module);
        const shared = table && this.nameOf(table);
        if (shared && this.layers.some((entry) => entry.name === shared)) {
          layer.shares = shared;
          layer.name ||= `${shared}.output`;
        }
        return layer;
      }
      case 'MaxPool2d':
      case 'AvgPool2d': {
        const window = size('kernel_size');
        const op = kind === 'MaxPool2d' ? 'max' : 'average';
        const name = own || `${op === 'max' ? 'max' : 'avg'}_pool_${at}`;
        if (window === null) return unread();
        const layer: NetworkLayer = { kind: 'pool', name, op, size: window };
        const stride = size('stride');
        if (stride !== null && stride !== window) layer.stride = stride;
        const padding = size('padding');
        if (padding) layer.padding = padding;
        return layer;
      }
      case 'AdaptiveAvgPool2d':
      case 'AdaptiveMaxPool2d': {
        const target = args.has('output_size') ? size('output_size') : 1;
        const name = own || `global_pool_${at}`;
        if (target === 1) return { kind: 'global-pool', name };
        this.notes.push(
          `${name} pools to ${target ?? 'an unknown size'}${target ? ` × ${target}` : ''}. It is left out, since maps of that size go through it unchanged.`,
        );
        return null;
      }
      case 'BatchNorm1d':
      case 'BatchNorm2d':
      case 'RMSNorm':
      case 'LayerNorm': {
        const op = kind.startsWith('Batch') ? 'batch' : 'layer';
        const layer: NetworkLayer = { kind: 'norm', name: own || `norm_${at}`, op };
        const features = size(op === 'batch' ? 'num_features' : 'normalized_shape');
        if (features !== null) this.expects.set(layer, features);
        if (kind === 'RMSNorm') this.asOther.set('RMSNorm', 'LayerNorm');
        return layer;
      }
      case 'LocalResponseNorm':
        return { kind: 'norm', name: own || `norm_${at}`, op: 'local-response' };
      case 'Embedding': {
        const vocab = size('num_embeddings');
        const width = size('embedding_dim');
        if (vocab === null || width === null) return unread();
        return { kind: 'embedding', name: own, vocab, width };
      }
      case 'LSTM':
      case 'GRU':
      case 'RNN': {
        const units = size('hidden_size');
        if (units === null) return unread();
        const both = args.get('bidirectional');
        if (both && truth(both)) {
          this.notes.push(`${own} reads both ways; it is drawn reading one way.`);
        }
        const layer: NetworkLayer = {
          kind: 'recurrent',
          name: own,
          cell: kind === 'LSTM' ? 'lstm' : kind === 'GRU' ? 'gru' : 'simple',
          units,
          layers: size('num_layers') ?? 1,
        };
        const start = step.after && this.nearest(step.after);
        if (start?.kind === 'recurrent') layer.state = start.name;
        return layer;
      }
      default: {
        const field = args.get('field');
        const name = own || (field?.kind === 'plain' ? String(field.value) : '');
        const seen = this.passed.get(type) ?? [];
        if (name && !seen.includes(name)) seen.push(name);
        this.passed.set(type, seen);
        if (module) this.explained.add(module);
        return null;
      }
    }
  }

  // --- What the drawing leaves out --------------------------------------------------------------

  private explain(): void {
    const { notes } = this;
    const called = new Set(this.steps.map((step) => step.module));
    const beside: string[] = [];
    const uncalled: string[] = [];
    for (const [module, name] of this.names) {
      if (this.drawn.has(module) || this.explained.has(module)) continue;
      const own = ownParameters(module, this.reader.tied.has(module));
      if (own === 0) continue;
      if (module.of && !module.args.size) {
        // Parameters that a class in the file makes itself.
        for (const [field, value] of module.fields) {
          if (value.kind !== 'tensor' || !value.owner) continue;
          beside.push(name ? `${name}.${field}` : field);
        }
      } else if (!called.has(module)) uncalled.push(name);
      else if (DRAWN.test(module.type)) beside.push(name);
      else {
        const others = this.passed.get(module.type) ?? [];
        this.passed.set(module.type, [...others, name]);
      }
    }
    for (const [given, drawnAs] of this.asOther) notes.push(`${given} is drawn as ${drawnAs}.`);
    if (this.unread.length) {
      const missing = (this.model.of && this.reader.missing.get(this.model.of)) ?? [];
      const why = missing.length ? `, since the file does not say what ${phrase(missing)} ${missing.length > 1 ? 'are' : 'is'}` : '';
      notes.push(`The sizes of ${phrase(this.unread)} could not be read${why}.`);
    }
    for (const [type, names] of this.passed) {
      if (!names.length) continue;
      const kind = type === 'unknown' ? '' : ` (${type})`;
      // A part from another package, whose size is not known either.
      const uncounted = type === 'unknown' || type.includes('.');
      const more = uncounted ? ', and does not count its parameters' : '';
      notes.push(`TrainLoss cannot draw ${phrase(names)}${kind} yet${more}.`);
    }
    if (beside.length) {
      const names = parents(beside);
      const [verb, are] = names.length > 1 ? ['run', 'are'] : ['runs', 'is'];
      notes.push(`${phrase(names)} ${verb} beside these layers and ${are} not drawn.`);
    }
    if (this.alsoReads.length) {
      const verb = this.alsoReads.length > 1 ? 'read' : 'reads';
      notes.push(
        `In the code, ${phrase(this.alsoReads)} also ${verb} an earlier layer, which is not drawn.`,
      );
    }
    if (this.shortcuts) {
      notes.push(
        this.shortcuts > 1
          ? `${this.shortcuts} shortcuts that add an earlier output back are not drawn.`
          : 'A shortcut that adds an earlier output back is not drawn.',
      );
    }
    if (uncalled.length) {
      notes.push(`forward() does not use ${phrase(parents(uncalled))}.`);
    }
    if (this.model.of && this.reader.guessed.has(this.model.of)) {
      notes.push('A loop whose length could not be read is followed once.');
    }
  }
}

/** Puts names that share a module together: a.0 and a.1 become a. */
function parents(names: readonly string[]): string[] {
  const groups = new Map<string, string[]>();
  for (const name of names) {
    const parent = /^(.+)\.\w+$/.exec(name)?.[1] ?? name;
    groups.set(parent, [...(groups.get(parent) ?? []), name]);
  }
  return [...groups].flatMap(([parent, own]) => (own.length > 1 ? [parent] : own));
}

/** What the names of the first and last module of a stack share: blocks.0.ln and blocks.5.mlp. */
function commonName(first: string, last: string, several: boolean): string {

  const a = first.split('.');
  const b = last.split('.');
  let shared = 0;
  while (shared < a.length && a[shared] === b[shared]) shared += 1;
  const name = a.slice(0, shared).join('.');
  return (several ? name.replace(/\.layers$/, '') : name) || 'transformer';
}

/** Reads a model into a network. `causal` says that its attention hides later words. */
export function readNetwork(
  reader: ModelReader,
  model: ModuleValue,
  causal: boolean,
): ReadNetwork {
  const trace = reader.trace(model);
  const network = new NetworkBuilder(reader, model, trace.steps, causal).build(trace.ends);
  if (!trace.followed && network.layers.length) {
    network.notes.unshift(
      'forward() could not be followed, so the layers are in the order __init__ makes them.',
    );
  }
  return network;
}
