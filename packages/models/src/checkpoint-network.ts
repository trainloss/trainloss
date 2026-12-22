import type { NetworkComponent } from './network';
import { elementCount, isBuffer, type TensorEntry } from './tensors';

/**
 * A layer view of any checkpoint, built from its tensor names and shapes alone. It is
 * what TrainLoss shows for architectures it has no description for: convolutional
 * networks, recurrent networks, vision transformers, encoder-decoder models and so on.
 */

export type ModuleRole = 'embedding' | 'convolution' | 'dense' | 'recurrent' | 'norm' | 'other';

export interface CheckpointModule {
  /** The tensor names without their last part, such as `model.layers.3.self_attn.q_proj`. */
  path: string;
  role: ModuleRole;
  /** Where the module sits in a transformer block, read from its name. */
  part: 'attention' | 'mlp' | null;
  tensors: TensorEntry[];
  parameters: number;
  /** Shape of the main weight, or of the largest tensor when there is no weight. */
  shape: number[];
  /** Output features, input features and kernel size where the shape gives them. */
  outputs: number;
  inputs: number;
  kernel: number[];
  /** For recurrent modules: stacked layers and gates per unit (4 for LSTM, 3 for GRU). */
  recurrent: { layers: number; gates: number; units: number } | null;
  /** The repeated block the module belongs to, such as `model.layers.3`, or null. */
  block: string | null;
}

export interface CheckpointNetwork {
  modules: CheckpointModule[];
  total: number;
  components: Record<NetworkComponent | 'other', number>;
  /** Elements in stored buffers such as batch norm statistics, which are not parameters. */
  bufferElements: number;
}

const STATISTICS = /(?:^|\.)(?:running_mean|running_var|num_batches_tracked)$/;
const RECURRENT_WEIGHT = /^weight_ih_l(\d+)(?:_reverse)?$/;

function isStatistic(name: string): boolean {
  return STATISTICS.test(name) || isBuffer(name);
}

function leaf(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot < 0 ? name : name.slice(dot + 1);
}

function parent(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot < 0 ? '' : name.slice(0, dot);
}

/** Order of a name within its parent module. Lower ranks come first. */
const RANKS: [RegExp, number][] = [
  [
    /^(?:embeddings?|embedder|embed_tokens|tokens?_embed|word_embeddings|wte|wpe|embed_positions|positions?_embed|position_embeddings|patch_embed|patch_embeddings|stem|shared|conv_stem)$/,
    0,
  ],
  [/^(?:post_attention_layernorm|layernorm_after|ffn_norm|mlp_norm|ln_?2|norm_?2)$/, 3],
  [
    /^(?:input_layernorm|layernorm_before|attention_norm|attn_norm|self_attn_layer_norm|ln_?1|norm_?1)$/,
    1,
  ],
  [/^(?:q|q_proj|query|wq|q_lin)$/, 2],
  [/^(?:k|k_proj|key|wk|k_lin)$/, 2.1],
  [/^(?:v|v_proj|value|wv|v_lin)$/, 2.2],
  [/^(?:o|o_proj|out_proj|wo|out_lin)$/, 2.3],
  [/(?:attn|attention)/i, 2.5],
  [/^(?:gate_proj|w1)$/, 4],
  [/^(?:up_proj|w3|fc1|c_fc|lin1|dense_h_to_4h|wi)$/, 4.1],
  [/^(?:down_proj|w2|fc2|lin2|dense_4h_to_h)$/, 4.2],
  [/^(?:mlp|ffn|feed_forward|intermediate|final_layer_norm)$/, 4],
  [/^encoder$/, 4.8],
  [/^decoder$/, 4.9],
  [/^(?:norm|ln_f|final_norm|final_layernorm|norm_f|layernorm|post_layernorm)$/, 8],
  [/^(?:lm_head|classifier|head|heads|fc|score|pooler|cls|qa_outputs|output|embed_out)$/, 9],
];

function rank(segment: string): number {
  for (const [pattern, value] of RANKS) if (pattern.test(segment)) return value;
  return 5;
}

/** Convolutions and linear layers come before the norm that follows them. */
function typeRank(segment: string): number {
  if (/(?:conv|linear|proj|dense|fc)/i.test(segment)) return 0;
  if (/(?:norm|bn|ln)/i.test(segment)) return 1;
  return 2;
}

function trailingNumber(segment: string): number {
  const match = /(\d+)$/.exec(segment);
  return match ? Number(match[1]) : Number.POSITIVE_INFINITY;
}

const isIndex = (segment: string) => /^\d+$/.test(segment);

/** Norms that open a stack, or are one of several, by name; any other one closes it. */
const OPENING_NORM = /embed|pre|input|\d$/i;

/** What is known about a part of a module path besides its name. */
interface Place {
  /** What the module is, when this is the last part of its path. */
  role: ModuleRole | undefined;
  /** Whether numbered blocks stand beside it. */
  besideBlocks: boolean;
}

/**
 * The rank of a part of a module path, which can depend on what the module is: in
 * PyTorch's word language model, `encoder` is the embedding and `decoder` the output
 * layer, while in T5 they are whole stacks. T5's `final_layer_norm` closes a stack, and
 * BART's is inside each block.
 */
function placeRank(segment: string, { role, besideBlocks }: Place): number {
  if (role === 'embedding') return 0;
  if (role === 'norm' && besideBlocks && !OPENING_NORM.test(segment)) return 8;
  if (
    role === 'dense' &&
    /^(?:decoder|head|classifier|output|out|fc|lm_head|proj_out)$/.test(segment)
  )
    return 9;
  if (role && /^(?:encoder|decoder)$/.test(segment)) return 5;
  return rank(segment);
}

function compareSegments(a: string, b: string, aPlace: Place, bPlace: Place): number {
  if (isIndex(a) && isIndex(b)) return Number(a) - Number(b);
  return (
    placeRank(a, aPlace) - placeRank(b, bPlace) ||
    trailingNumber(a) - trailingNumber(b) ||
    typeRank(a) - typeRank(b) ||
    a.localeCompare(b)
  );
}

/**
 * Orders module paths the way the model most likely runs them: numbered layers in
 * numeric order, embeddings first, attention before the MLP, and output heads last.
 * `roleOf` gives the role of a module path when it is known.
 */
export function orderModules(
  paths: string[],
  roleOf: (path: string) => ModuleRole | undefined = () => undefined,
): string[] {
  // The modules that hold a numbered list of blocks.
  const stacks = new Set<string>();
  for (const path of paths) {
    const segments = path.split('.');
    const index = segments.findIndex(isIndex);
    if (index > 0 && index < segments.length - 1)
      stacks.add(segments.slice(0, index - 1).join('.'));
  }
  const split = paths.map((path) => ({ path, role: roleOf(path), segments: path.split('.') }));
  type Entry = (typeof split)[number];
  const compare = (left: Entry, right: Entry): number => {
    const length = Math.min(left.segments.length, right.segments.length);
    for (let index = 0; index < length; index += 1) {
      const [a, b] = [left.segments[index]!, right.segments[index]!];
      if (a === b) continue;
      const besideBlocks = stacks.has(left.segments.slice(0, index).join('.'));
      const place = ({ role, segments }: Entry): Place => ({
        role: index === segments.length - 1 ? role : undefined,
        besideBlocks,
      });
      return compareSegments(a, b, place(left), place(right));
    }
    return left.segments.length - right.segments.length;
  };
  return split.sort(compare).map((entry) => entry.path);
}

/**
 * Whether the parts of a numbered list are blocks themselves: they hold more than one level
 * of modules and are mostly alike, as the layers of a ResNet stage are. T5 numbers the
 * attention and the feed-forward half of a block, which are not. `parts` has the paths
 * inside each part.
 */
function repeats(parts: Iterable<Set<string>>): boolean {
  const uses = new Map<string, number>();
  for (const part of parts) for (const path of part) uses.set(path, (uses.get(path) ?? 0) + 1);
  const shared = [...uses.values()].filter((times) => times > 1).length;
  return shared * 2 >= uses.size && [...uses.keys()].some((path) => path.includes('.'));
}

/**
 * The repeated block each module belongs to, or null: the path up to its first numbered
 * part, and on through the next one while that list is made of blocks too, so
 * `stages.0.layers.1.layer.2.convolution` belongs to `stages.0.layers.1`.
 */
export function blocksOf(paths: string[]): (string | null)[] {
  const lists = new Map<string, Map<string, Set<string>>>();
  for (const path of paths) {
    const segments = path.split('.');
    segments.forEach((segment, index) => {
      if (!isIndex(segment)) return;
      const name = segments.slice(0, index).join('.');
      const list = lists.get(name) ?? new Map<string, Set<string>>();
      const part = list.get(segment) ?? new Set<string>();
      lists.set(name, list.set(segment, part.add(segments.slice(index + 1).join('.'))));
    });
  }
  const repeating = new Set(
    [...lists].filter(([, parts]) => repeats(parts.values())).map(([name]) => name),
  );
  return paths.map((path) => {
    const segments = path.split('.');
    const numbered = segments.flatMap((segment, index) => (isIndex(segment) ? [index] : []));
    let [end] = numbered;
    if (end === undefined) return null;
    for (const next of numbered.slice(1)) {
      if (!repeating.has(segments.slice(0, next).join('.'))) break;
      end = next;
    }
    return segments.slice(0, end + 1).join('.');
  });
}

function partOf(path: string): 'attention' | 'mlp' | null {
  const lower = path.toLowerCase();
  if (/(?:post_attention|layernorm_after|ffn_norm|mlp_norm)/.test(lower)) return null;
  if (/(?:attn|attention|selfattention|encdecattention)/.test(lower)) return 'attention';
  if (/(?:mlp|ffn|feed_forward|intermediate|densereludense|\.output\.dense$)/.test(lower))
    return 'mlp';
  return null;
}

const EMBEDDING_NAME = /(?:embed|wte|wpe|shared$|word|vocab|lookup)/i;
const NORM_NAME = /(?:norm|(?:^|[._])ln|(?:^|[._])bn|layernorm|batchnorm)/i;

function describeModule(path: string, tensors: TensorEntry[]): Omit<CheckpointModule, 'block'> {
  const parameters = tensors.reduce((sum, tensor) => sum + elementCount(tensor.shape), 0);
  const largest = tensors.reduce((best, tensor) =>
    elementCount(tensor.shape) > elementCount(best.shape) ? tensor : best,
  );
  const base = {
    path,
    part: partOf(path),
    tensors,
    parameters,
    recurrent: null,
    kernel: [] as number[],
  };

  const recurrent = tensors.filter((tensor) => RECURRENT_WEIGHT.test(leaf(tensor.name)));
  if (recurrent.length) {
    const first = recurrent[0]!;
    const hidden = tensors.find((tensor) => /^weight_hh_l0$/.test(leaf(tensor.name)));
    const units = hidden?.shape[1] ?? first.shape[0]!;
    const layers = new Set(recurrent.map((tensor) => RECURRENT_WEIGHT.exec(leaf(tensor.name))![1]))
      .size;
    return {
      ...base,
      role: 'recurrent',
      shape: first.shape,
      outputs: units,
      inputs: first.shape[1] ?? 0,
      recurrent: { layers, gates: Math.round(first.shape[0]! / units), units },
    };
  }

  const weight = tensors.find((tensor) =>
    ['weight', 'kernel', 'scale'].includes(leaf(tensor.name)),
  );
  const name = leaf(path);
  if (!weight) {
    const role: ModuleRole = /(?:pos|embed|token)/i.test(path) ? 'embedding' : 'other';
    return {
      ...base,
      role,
      shape: largest.shape,
      outputs: largest.shape[largest.shape.length - 1] ?? 1,
      inputs: largest.shape[largest.shape.length - 2] ?? 1,
    };
  }
  const shape = weight.shape;
  if (shape.length >= 3) {
    return {
      ...base,
      role: 'convolution',
      shape,
      outputs: shape[0]!,
      inputs: shape[1]!,
      kernel: shape.slice(2),
    };
  }
  if (shape.length === 2) {
    const embedding = EMBEDDING_NAME.test(name) && !/(?:proj|out)/.test(name);
    return {
      ...base,
      role: embedding ? 'embedding' : 'dense',
      shape,
      // Embedding tables are [rows, width]; linear layers store [out, in].
      outputs: embedding ? shape[1]! : shape[0]!,
      inputs: embedding ? shape[0]! : shape[1]!,
    };
  }
  const isNorm = NORM_NAME.test(name) || shape.length === 1;
  return {
    ...base,
    role: isNorm ? 'norm' : 'other',
    shape,
    outputs: shape[0] ?? 1,
    inputs: shape[0] ?? 1,
  };
}

const ROLE_COMPONENT: Record<ModuleRole, NetworkComponent | 'other'> = {
  embedding: 'embedding',
  convolution: 'convolution',
  dense: 'dense',
  recurrent: 'recurrent',
  norm: 'norm',
  other: 'other',
};

export function moduleComponent(module: CheckpointModule): NetworkComponent | 'other' {
  if (module.role === 'dense' && module.part) return module.part;
  return ROLE_COMPONENT[module.role];
}

/** Groups a checkpoint's tensors into modules and puts them in running order. */
export function networkFromTensors(tensors: readonly TensorEntry[]): CheckpointNetwork {
  const groups = new Map<string, TensorEntry[]>();
  let bufferElements = 0;
  for (const tensor of tensors) {
    if (isStatistic(tensor.name)) {
      bufferElements += elementCount(tensor.shape);
      continue;
    }
    const path = parent(tensor.name) || tensor.name;
    const list = groups.get(path);
    if (list) list.push(tensor);
    else groups.set(path, [tensor]);
  }

  const byPath = new Map(
    [...groups].map(([path, entries]) => [path, describeModule(path, entries)] as const),
  );
  const roleOf = (path: string) => byPath.get(path)?.role;
  const described = orderModules([...byPath.keys()], roleOf).map((path) => byPath.get(path)!);

  // A block with a single module is not worth drawing as a block.
  const blockSizes = new Map<string, number>();
  const blocks = blocksOf(described.map((module) => module.path));
  for (const block of blocks) {
    if (block) blockSizes.set(block, (blockSizes.get(block) ?? 0) + 1);
  }
  const modules: CheckpointModule[] = described.map((module, index) => {
    const block = blocks[index] ?? null;
    return { ...module, block: block && (blockSizes.get(block) ?? 0) > 1 ? block : null };
  });

  const components: Record<NetworkComponent | 'other', number> = {
    embedding: 0,
    convolution: 0,
    dense: 0,
    recurrent: 0,
    attention: 0,
    mlp: 0,
    norm: 0,
    other: 0,
  };
  for (const module of modules) components[moduleComponent(module)] += module.parameters;
  return {
    modules,
    total: modules.reduce((sum, module) => sum + module.parameters, 0),
    components,
    bufferElements,
  };
}
