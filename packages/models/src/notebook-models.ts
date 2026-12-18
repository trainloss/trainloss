import { analyzeNetwork, type Activation, type NetworkLayer, type NetworkSpec } from './network';

/**
 * Finds the models a notebook or Python file defines, without running it: PyTorch
 * `nn.Module` classes are read into a network spec that keeps the code's own layer
 * names, and models loaded from torchvision or the Hugging Face Hub are pointed at the
 * matching built-in or Hub model.
 */

export type FoundModel =
  | {
      kind: 'network';
      className: string;
      /** Null when no layers could be read. */
      spec: NetworkSpec | null;
      /** Layers left out or guesses made, in words. */
      notes: string[];
      /** Why the spec does not fit together, if it does not. */
      error: string | null;
    }
  | { kind: 'builtin'; id: string; call: string }
  | { kind: 'hub'; repo: string; call: string };

/** The code cells of a notebook, joined, with IPython magics and shell lines left out. */
export function notebookCode(json: string): string {
  const notebook = JSON.parse(json) as {
    cells?: { cell_type?: string; source?: string | string[] }[];
  };
  return (notebook.cells ?? [])
    .filter((cell) => cell.cell_type === 'code')
    .map((cell) => (Array.isArray(cell.source) ? cell.source.join('') : (cell.source ?? '')))
    .map((source) =>
      source
        .split('\n')
        .filter((line) => !/^\s*[%!]/.test(line))
        .join('\n'),
    )
    .join('\n\n');
}

/**
 * Removes comments, keeping line breaks, so commented-out layers are not read. Strings
 * are kept as they are (a `#` inside one is not a comment); docstrings are blanked.
 */
function stripComments(code: string): string {
  let out = '';
  let i = 0;
  while (i < code.length) {
    const char = code[i]!;
    if (char === '#') {
      while (i < code.length && code[i] !== '\n') i += 1;
      continue;
    }
    if (char === '"' || char === "'") {
      const triple = code.startsWith(char.repeat(3), i);
      const end = triple ? char.repeat(3) : char;
      let j = i + end.length;
      while (j < code.length && !code.startsWith(end, j)) {
        if (code[j] === '\\') j += 1;
        else if (!triple && code[j] === '\n') break;
        j += 1;
      }
      const text = code.slice(i, j + end.length);
      out += triple ? text.replace(/[^\n]/g, ' ') : text;
      i = j + end.length;
      continue;
    }
    out += char;
    i += 1;
  }
  return out;
}

function indentOf(line: string): number {
  return line.length - line.trimStart().length;
}

/** The lines indented under the header at `start`, until the indentation returns. */
function blockAfter(lines: string[], start: number): { lines: string[]; end: number } {
  const header = indentOf(lines[start]!);
  const body: string[] = [];
  let i = start + 1;
  for (; i < lines.length; i += 1) {
    const line = lines[i]!;
    if (line.trim() && indentOf(line) <= header) break;
    body.push(line);
  }
  return { lines: body, end: i };
}

/** Logical statements: lines joined while brackets are open. */
function statements(lines: string[]): string[] {
  const out: string[] = [];
  let current = '';
  let depth = 0;
  for (const line of lines) {
    current = current ? `${current} ${line.trim()}` : line.trim();
    for (const char of line) {
      if ('([{'.includes(char)) depth += 1;
      else if (')]}'.includes(char)) depth = Math.max(0, depth - 1);
    }
    if (depth === 0 && !current.endsWith('\\')) {
      if (current) out.push(current);
      current = '';
    } else if (current.endsWith('\\')) current = current.slice(0, -1);
  }
  if (current) out.push(current);
  return out;
}

/** Splits at top-level commas. */
function splitArgs(text: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i]!;
    if ('([{'.includes(char)) depth += 1;
    else if (')]}'.includes(char)) depth -= 1;
    else if (char === ',' && depth === 0) {
      parts.push(text.slice(start, i).trim());
      start = i + 1;
    }
  }
  const last = text.slice(start).trim();
  if (last) parts.push(last);
  return parts;
}

/** The index of the bracket that closes the one at `open`. */
function closing(text: string, open: number): number {
  let depth = 0;
  for (let i = open; i < text.length; i += 1) {
    if ('([{'.includes(text[i]!)) depth += 1;
    else if (')]}'.includes(text[i]!)) {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  return text.length - 1;
}

interface Call {
  /** Such as `nn.Conv2d` or `self.conv1`. */
  callee: string;
  positional: string[];
  keywords: Map<string, string>;
}

function parseCall(text: string): Call | null {
  const match = /^([\w.]+)\s*\(/.exec(text.trim());
  if (!match) return null;
  const trimmed = text.trim();
  const open = trimmed.indexOf('(');
  const close = closing(trimmed, open);
  const args = splitArgs(trimmed.slice(open + 1, close));
  const positional: string[] = [];
  const keywords = new Map<string, string>();
  for (const arg of args) {
    const keyword = /^(\w+)\s*=(?!=)\s*([\s\S]+)$/.exec(arg);
    if (keyword) keywords.set(keyword[1]!, keyword[2]!.trim());
    else if (!arg.startsWith('*')) positional.push(arg);
  }
  return { callee: match[1]!, positional, keywords };
}

/** Evaluates integer arithmetic over known names: `16 * 5 * 5`, `num_classes`, `(3, 3)`. */
function evaluate(text: string | undefined, names: ReadonlyMap<string, number>): number | null {
  if (text === undefined) return null;
  const expression = text.trim();
  // A tuple or list such as (3, 3) gives its first value: the networks here are square.
  if (/^[([]/.test(expression)) {
    const inner = splitArgs(expression.slice(1, closing(expression, 0)));
    if (inner.length > 1 || expression.endsWith(',)')) return evaluate(inner[0], names);
  }
  const tokens = expression.match(/\d+(?:\.\d+)?|[A-Za-z_][\w.]*|\/\/|[-+*/%()]/g);
  if (!tokens || tokens.join('') !== expression.replace(/\s+/g, '')) return null;
  const result = arithmetic(tokens, names);
  return result !== null && Number.isFinite(result) ? Math.floor(result) : null;
}

/** + - * / // % and brackets over numbers and known names; null for anything else. */
function arithmetic(tokens: string[], names: ReadonlyMap<string, number>): number | null {
  let at = 0;
  const atom = (): number | null => {
    const token = tokens[at++];
    if (token === undefined) return null;
    if (token === '-') {
      const value = atom();
      return value === null ? null : -value;
    }
    if (token === '(') {
      const value = sum();
      return tokens[at++] === ')' ? value : null;
    }
    if (/^\d/.test(token)) return Number(token);
    return names.get(token) ?? names.get(token.replace(/^self\./, '')) ?? null;
  };
  const product = (): number | null => {
    let value = atom();
    while (value !== null && ['*', '/', '//', '%'].includes(tokens[at] ?? '')) {
      const op = tokens[at++]!;
      const right = atom();
      if (right === null) return null;
      if (op === '*') value *= right;
      else if (op === '%') value %= right;
      else value = op === '//' ? Math.floor(value / right) : value / right;
    }
    return value;
  };
  const sum = (): number | null => {
    let value = product();
    while (value !== null && (tokens[at] === '+' || tokens[at] === '-')) {
      const op = tokens[at++]!;
      const right = product();
      if (right === null) return null;
      value = op === '+' ? value + right : value - right;
    }
    return value;
  };
  const value = sum();
  return at === tokens.length ? value : null;
}

function truthy(text: string | undefined): boolean | null {
  if (text === undefined) return null;
  if (text === 'True') return true;
  if (text === 'False') return false;
  return null;
}

const ACTIVATIONS: Record<string, Activation> = {
  relu: 'relu',
  relu6: 'relu',
  leaky_relu: 'relu',
  leakyrelu: 'relu',
  elu: 'relu',
  selu: 'relu',
  silu: 'gelu',
  gelu: 'gelu',
  tanh: 'tanh',
  sigmoid: 'sigmoid',
  softmax: 'softmax',
  log_softmax: 'softmax',
  logsoftmax: 'softmax',
};

/** The activation a call stands for, such as `F.relu`, `nn.ReLU` or `torch.sigmoid`. */
function activationOf(callee: string): Activation | null {
  const last = callee.split('.').pop()!.toLowerCase();
  if (
    !/^(nn|f|torch|functional|nn\.functional|torch\.nn\.functional|torch\.nn)$/i.test(
      callee.split('.').slice(0, -1).join('.') || 'nn',
    )
  ) {
    return null;
  }
  return ACTIVATIONS[last] ?? null;
}

interface Built {
  layers: NetworkLayer[];
  notes: string[];
  /** in_features and in_channels the code states, by layer name, to check the input shape. */
  expects: Map<string, number>;
}

const NAMED_LAYER = /^(?:torch\.)?(?:nn\.)?(\w+)$/;

/** Layers for one module expression, named the way PyTorch names them. */
function moduleLayers(
  name: string,
  expression: string,
  names: ReadonlyMap<string, number>,
  built: Built,
): void {
  const call = parseCall(expression);
  if (!call) {
    built.notes.push(`${name} is not a module TrainLoss reads`);
    return;
  }
  const kind = NAMED_LAYER.exec(call.callee)?.[1] ?? call.callee;
  const arg = (index: number, keyword: string) =>
    call.keywords.get(keyword) ?? call.positional[index];
  const number = (index: number, keyword: string) => evaluate(arg(index, keyword), names);
  const previous = built.layers[built.layers.length - 1];
  const activation = activationOf(call.callee.includes('.') ? call.callee : `nn.${call.callee}`);
  if (activation) {
    // Embeddings and recurrent layers have no activation to set.
    if (
      previous &&
      (previous.kind === 'conv' ||
        previous.kind === 'dense' ||
        previous.kind === 'pool' ||
        previous.kind === 'norm')
    ) {
      previous.activation = activation;
    }
    return;
  }
  switch (kind) {
    case 'Sequential': {
      call.positional.forEach((child, index) =>
        moduleLayers(`${name}.${index}`, child, names, built),
      );
      return;
    }
    case 'Conv2d': {
      const filters = number(1, 'out_channels');
      const kernel = number(2, 'kernel_size');
      if (filters === null || kernel === null) {
        built.notes.push(`${name}: could not read the filter count or kernel size`);
        return;
      }
      const inChannels = number(0, 'in_channels');
      if (inChannels !== null) built.expects.set(name, inChannels);
      const padding = arg(4, 'padding');
      const layer: NetworkLayer = { kind: 'conv', name, filters, kernel };
      const stride = number(3, 'stride');
      if (stride && stride !== 1) layer.stride = stride;
      const pad =
        padding === "'same'" || padding === '"same"'
          ? Math.floor(kernel / 2)
          : evaluate(padding, names);
      if (pad) layer.padding = pad;
      const groups = number(6, 'groups');
      if (groups && groups !== 1) layer.groups = groups;
      if (truthy(call.keywords.get('bias')) === false) layer.bias = 'none';
      built.layers.push(layer);
      return;
    }
    case 'Linear': {
      const units = number(1, 'out_features');
      if (units === null) {
        built.notes.push(`${name}: could not read the number of outputs`);
        return;
      }
      const inputs = number(0, 'in_features');
      if (inputs !== null) built.expects.set(name, inputs);
      const layer: NetworkLayer = { kind: 'dense', name, units };
      if (truthy(call.keywords.get('bias')) === false) layer.bias = false;
      built.layers.push(layer);
      return;
    }
    case 'MaxPool2d':
    case 'AvgPool2d': {
      const size = number(0, 'kernel_size');
      if (size === null) {
        built.notes.push(`${name}: could not read the window size`);
        return;
      }
      const layer: NetworkLayer = {
        kind: 'pool',
        name,
        op: kind === 'MaxPool2d' ? 'max' : 'average',
        size,
      };
      const stride = number(1, 'stride');
      if (stride !== null && stride !== size) layer.stride = stride;
      const padding = number(2, 'padding');
      if (padding) layer.padding = padding;
      built.layers.push(layer);
      return;
    }
    case 'AdaptiveAvgPool2d':
    case 'AdaptiveMaxPool2d': {
      const size = number(0, 'output_size');
      if (size !== 1)
        built.notes.push(
          `${name} pools to ${size ?? 'a'} × ${size ?? 'given'} size; it is drawn as pooling to 1 × 1`,
        );
      built.layers.push({ kind: 'global-pool', name });
      return;
    }
    case 'BatchNorm2d':
    case 'BatchNorm1d':
      built.layers.push({ kind: 'norm', name, op: 'batch' });
      return;
    case 'LayerNorm':
      built.layers.push({ kind: 'norm', name, op: 'layer' });
      return;
    case 'LocalResponseNorm':
      built.layers.push({ kind: 'norm', name, op: 'local-response' });
      return;
    case 'Embedding': {
      const vocab = number(0, 'num_embeddings');
      const width = number(1, 'embedding_dim');
      if (vocab === null || width === null) {
        built.notes.push(`${name}: could not read the vocabulary or width`);
        return;
      }
      built.layers.push({ kind: 'embedding', name, vocab, width });
      return;
    }
    case 'LSTM':
    case 'GRU':
    case 'RNN': {
      const units = number(1, 'hidden_size');
      if (units === null) {
        built.notes.push(`${name}: could not read the hidden size`);
        return;
      }
      const layers = number(2, 'num_layers') ?? 1;
      if (truthy(call.keywords.get('bidirectional')))
        built.notes.push(`${name} is bidirectional; it is drawn reading one way`);
      built.layers.push({
        kind: 'recurrent',
        name,
        cell: kind === 'LSTM' ? 'lstm' : kind === 'GRU' ? 'gru' : 'simple',
        units,
        layers,
      });
      return;
    }
    case 'Dropout':
    case 'Dropout2d':
    case 'Flatten':
    case 'Identity':
      // Dropout only acts in training, and dense layers flatten maps themselves.
      return;
    default:
      built.notes.push(`${name} (${call.callee}) is left out: TrainLoss does not draw it yet`);
  }
}

/** Names with integer values: module-level constants and __init__ defaults. */
function constants(code: string): Map<string, number> {
  const names = new Map<string, number>();
  for (const match of code.matchAll(/^([A-Za-z_]\w*)\s*=\s*([\d\s+\-*/().]+)$/gm)) {
    const value = evaluate(match[2], names);
    if (value !== null) names.set(match[1]!, value);
  }
  return names;
}

const DATASETS: [RegExp, number[]][] = [
  [/\b(?:Fashion|K|E)?MNIST\b/, [1, 28, 28]],
  [/\bCIFAR(?:10|100)\b|\bSVHN\b/, [3, 32, 32]],
  [/\bSTL10\b/, [3, 96, 96]],
  [/\bImageNet\b|\bImageFolder\b|\bFood101\b|\bCaltech\w*\b/, [3, 224, 224]],
];

/** The input shape the code suggests: an example tensor, a dataset or a resize. */
function inputHints(code: string): { shape: number[]; reason: string }[] {
  const hints: { shape: number[]; reason: string }[] = [];
  for (const match of code.matchAll(
    /torch\.(?:randn|rand|zeros|ones|empty)\s*\(\s*\(?([\d\s,]+)\)?/g,
  )) {
    const sizes = match[1]!
      .split(',')
      .map((part) => Number(part.trim()))
      .filter((value) => Number.isInteger(value) && value > 0);
    if (sizes.length >= 2)
      hints.push({ shape: sizes.slice(1), reason: `the example tensor ${match[0].trim()}…)` });
  }
  const resize = /(?:Resize|RandomResizedCrop|CenterCrop)\s*\(\s*\(?\s*(\d+)/.exec(code);
  for (const [pattern, shape] of DATASETS) {
    const found = pattern.exec(code);
    if (!found) continue;
    const size = resize ? Number(resize[1]) : shape[1]!;
    const channels = /Grayscale/.test(code) ? 1 : shape[0]!;
    hints.push({
      shape: [channels, size, size],
      reason: `the ${found[0]} dataset${resize ? ` resized to ${size}` : ''}`,
    });
  }
  return hints;
}

/** Fits an input shape so every layer's stated input size matches. */
function fitInput(
  layers: NetworkLayer[],
  expects: Map<string, number>,
  hints: { shape: number[]; reason: string }[],
) {
  const first = layers[0];
  if (!first || first.kind === 'embedding')
    return { spec: { layers }, reason: null as string | null };
  const firstChannels = first.kind === 'conv' ? expects.get(first.name) : undefined;
  const firstWidth = first.kind === 'dense' ? expects.get(first.name) : undefined;
  const candidates: { shape: number[]; reason: string }[] = [...hints];
  if (firstWidth !== undefined)
    candidates.push({ shape: [firstWidth], reason: `${first.name} reads ${firstWidth} values` });
  const channels = firstChannels ?? 3;
  for (const size of [28, 32, 224, 64, 96, 128, 227, 256, 299, 48, 16, 20]) {
    candidates.push({
      shape: [channels, size, size],
      reason: `the layer sizes fit ${channels} × ${size} × ${size}`,
    });
  }
  // A flat first layer reading an image, as in a multilayer perceptron on MNIST.
  if (firstWidth !== undefined) {
    const side = Math.round(Math.sqrt(firstWidth));
    if (side * side === firstWidth)
      candidates.push({
        shape: [1, side, side],
        reason: `${first.name} reads a ${side} × ${side} image`,
      });
  }
  let fallback: { spec: NetworkSpec; reason: string } | null = null;
  for (const candidate of candidates) {
    const spec: NetworkSpec = {
      layers: [
        { kind: 'input', name: 'input', shape: candidate.shape, description: candidate.reason },
        ...layers,
      ],
    };
    let analysis;
    try {
      analysis = analyzeNetwork(spec);
    } catch {
      continue;
    }
    fallback ??= { spec, reason: candidate.reason };
    const fits = analysis.layers.every((entry) => {
      const expected = expects.get(entry.layer.name);
      if (expected === undefined || !entry.input) return true;
      if (entry.layer.kind === 'conv') return entry.input[0] === expected;
      if (entry.layer.kind === 'dense') {
        const size = entry.sequence
          ? entry.input[entry.input.length - 1]!
          : entry.input.reduce((a, b) => a * b, 1);
        return size === expected;
      }
      return true;
    });
    if (fits) return { spec, reason: candidate.reason };
  }
  return (
    fallback ?? {
      spec: {
        layers: [
          { kind: 'input', name: 'input', shape: [channels, 32, 32], description: 'a guess' },
          ...layers,
        ] as NetworkLayer[],
      },
      reason: 'a guess',
    }
  );
}

interface CallSite {
  callee: string;
  open: number;
  close: number;
  args: string;
}

/** Calls in a statement, in the order Python evaluates them: inner calls first. */
function callsIn(statement: string): CallSite[] {
  const sites: CallSite[] = [];
  for (const match of statement.matchAll(/([A-Za-z_][\w.]*)\s*\(/g)) {
    const open = match.index + match[0].length - 1;
    const close = closing(statement, open);
    sites.push({ callee: match[1]!, open, close, args: statement.slice(open + 1, close) });
  }
  // Method calls such as x.relu() or x.view(...) also count.
  return sites.sort((a, b) => a.close - b.close);
}

function readClass(
  name: string,
  body: string[],
  names: Map<string, number>,
  hints: { shape: number[]; reason: string }[],
): FoundModel {
  const notes: string[] = [];
  let init: string[] = [];
  let forward: string[] = [];
  for (let i = 0; i < body.length; i += 1) {
    const header = /^\s*def\s+(\w+)\s*\(([^)]*)\)/.exec(body[i]!);
    if (!header) continue;
    const block = blockAfter(body, i).lines;
    if (header[1] === '__init__') {
      init = block;
      // Defaults such as num_classes=10 count as known values.
      for (const param of splitArgs(header[2]!)) {
        const match = /^(\w+)\s*(?::[^=]+)?=\s*(.+)$/.exec(param);
        const value = match ? evaluate(match[2], names) : null;
        if (match && value !== null) names.set(match[1]!, value);
      }
    }
    if (header[1] === 'forward') forward = block;
  }
  const modules = new Map<string, string>();
  for (const statement of statements(init)) {
    const assignment = /^self\.(\w+)\s*(?::[^=]+)?=\s*([\s\S]+)$/.exec(statement);
    if (assignment && /^[\w.]+\s*\(/.test(assignment[2]!))
      modules.set(assignment[1]!, assignment[2]!);
    const constant = /^(?:self\.)?(\w+)\s*=\s*([\d\s+\-*/().]+)$/.exec(statement);
    if (constant) {
      const value = evaluate(constant[2], names);
      if (value !== null) names.set(constant[1]!, value);
    }
  }
  const built: Built = { layers: [], notes, expects: new Map() };
  const used = new Set<string>();
  const previousActivation = (activation: Activation) => {
    const last = built.layers[built.layers.length - 1];
    if (
      last &&
      (last.kind === 'conv' ||
        last.kind === 'dense' ||
        last.kind === 'pool' ||
        last.kind === 'norm')
    ) {
      last.activation = activation;
    }
  };
  for (const statement of statements(forward)) {
    for (const site of callsIn(statement)) {
      const member = /^self\.(\w+)$/.exec(site.callee);
      if (member) {
        const expression = modules.get(member[1]!);
        if (expression) {
          moduleLayers(member[1]!, expression, names, built);
          used.add(member[1]!);
        }
        continue;
      }
      const tail = site.callee.split('.').pop()!;
      const prefix = site.callee.slice(0, -tail.length - 1);
      const functional = /^(F|torch|nn\.functional|torch\.nn\.functional|functional)$/.test(prefix);
      const method = !functional && prefix !== '' && !prefix.startsWith('self');
      if ((functional || method) && ACTIVATIONS[tail.toLowerCase()]) {
        previousActivation(ACTIVATIONS[tail.toLowerCase()]!);
      } else if (functional && /^(max_pool2d|avg_pool2d)$/.test(tail)) {
        const args = splitArgs(site.args);
        const size = evaluate(args[1], names);
        if (size !== null) {
          const stride = evaluate(args[2], names);
          const layer: NetworkLayer = {
            kind: 'pool',
            name: `${tail.replace('_pool2d', '')}_pool_${built.layers.length}`,
            op: tail === 'max_pool2d' ? 'max' : 'average',
            size,
          };
          if (stride !== null && stride !== size) layer.stride = stride;
          built.layers.push(layer);
        }
      } else if (functional && /^adaptive_(avg|max)_pool2d$/.test(tail)) {
        built.layers.push({ kind: 'global-pool', name: `global_pool_${built.layers.length}` });
      }
    }
  }
  // Without a readable forward, modules go in the order __init__ makes them.
  if (!built.layers.length) {
    for (const [member, expression] of modules) moduleLayers(member, expression, names, built);
    if (built.layers.length)
      notes.push('The order comes from __init__, since forward() could not be followed');
  } else {
    for (const member of modules.keys()) {
      if (
        !used.has(member) &&
        /^(?:torch\.)?(?:nn\.)?(Conv2d|Linear|LSTM|GRU|RNN|Embedding|Sequential)\b/.test(
          modules.get(member)!,
        )
      ) {
        notes.push(`${member} is made in __init__ but forward() does not call it`);
      }
    }
  }
  if (!built.layers.length)
    return {
      kind: 'network',
      className: name,
      spec: null,
      notes,
      error: 'No layers TrainLoss can read',
    };
  const { spec, reason } = fitInput(built.layers, built.expects, hints);
  if (reason && spec.layers[0]?.kind === 'input')
    notes.unshift(`Input ${spec.layers[0].shape.join(' × ')}, from ${reason}`);
  let error: string | null = null;
  try {
    analyzeNetwork(spec);
  } catch (caught) {
    error = caught instanceof Error ? caught.message : String(caught);
  }
  return { kind: 'network', className: name, spec, notes, error };
}

const TORCHVISION: [RegExp, string][] = [
  [/((?:\w+\.)*resnet50)\s*\(/, 'resnet-50'],
  [/((?:\w+\.)*vgg16(?:_bn)?)\s*\(/, 'vgg-16'],
  [/((?:\w+\.)*alexnet)\s*\(/, 'alexnet'],
];

/** Every model the code defines or loads. */
export function findModels(source: string): FoundModel[] {
  const code = stripComments(source);
  const lines = code.split('\n');
  const names = constants(code);
  const hints = inputHints(source);
  const found: FoundModel[] = [];
  for (let i = 0; i < lines.length; i += 1) {
    const header = /^(\s*)class\s+(\w+)\s*\(([^)]*)\)\s*:/.exec(lines[i]!);
    if (!header || !/\b(?:nn\.)?Module\b/.test(header[3]!)) continue;
    const block = blockAfter(lines, i);
    found.push(readClass(header[2]!, block.lines, new Map(names), hints));
    i = block.end - 1;
  }
  for (const [pattern, id] of TORCHVISION) {
    const match = pattern.exec(code);
    if (match) found.push({ kind: 'builtin', id, call: match[1]! });
  }
  for (const match of source.matchAll(
    /(\w+)\.from_pretrained\s*\(\s*["']([\w.-]+\/[\w.-]+|[\w.-]+)["']/g,
  )) {
    if (/Tokenizer|Processor|Config/.test(match[1]!)) continue;
    const repo = match[2]!;
    if (!found.some((entry) => entry.kind === 'hub' && entry.repo === repo)) {
      found.push({ kind: 'hub', repo, call: `${match[1]}.from_pretrained` });
    }
  }
  return found;
}
