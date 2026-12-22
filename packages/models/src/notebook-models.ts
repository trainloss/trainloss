import { analyzeNetwork, formatShape, type NetworkLayer, type NetworkSpec } from './network';
import type { ModuleValue } from './python/interpret';
import { count, readNetwork } from './python/layers';
import { parsePython } from './python/syntax';
import { ModelReader } from './python/torch';
import { networkParameters, pytorchParameterCount } from './sim/parameters';

/**
 * Finds the models a notebook or Python file defines, without running it: PyTorch
 * `nn.Module` classes are read into a network spec that keeps the code's own layer
 * names, and models loaded from torchvision or the Hugging Face Hub are pointed at the
 * matching built-in or Hub model.
 */

export type FoundModel =
  | NetworkModel
  | { kind: 'builtin'; id: string; call: string }
  | { kind: 'hub'; repo: string; call: string };

interface NetworkModel {
  kind: 'network';
  className: string;
  /** Null when no layers could be read. */
  spec: NetworkSpec | null;
  /** Layers left out or guesses made, in words. */
  notes: string[];
  /** Why the spec does not fit together, if it does not. */
  error: string | null;
}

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

const DATASETS: [RegExp, number[]][] = [
  [/\b(?:Fashion|K|E)?MNIST\b/, [1, 28, 28]],
  [/\bCIFAR(?:10|100)\b|\bSVHN\b/, [3, 32, 32]],
  [/\bSTL10\b/, [3, 96, 96]],
  [/\bImageNet\b|\bImageFolder\b|\bFood101\b|\bCaltech\w*\b/, [3, 224, 224]],
];

interface Hint {
  shape: number[];
  /** What the values are, for the input layer. */
  holds: string;
  /** Where the shape comes from. */
  why: string;
}

/** The input shapes the code suggests: an example tensor, a dataset or a resize. */
function inputHints(code: string): Hint[] {
  const hints: Hint[] = [];
  for (const [, name, inside] of code.matchAll(
    /torch\.(randn|rand|zeros|ones|empty)\s*\(\s*\(?([\d\s,]+)\)?/g,
  )) {
    const sizes = inside!
      .split(',')
      .map((part) => Number(part.trim()))
      .filter((value) => Number.isInteger(value) && value > 0);
    if (sizes.length < 2) continue;
    const example = `torch.${name}(${sizes.join(', ')})`;
    hints.push({
      shape: sizes.slice(1),
      holds: `values shaped like ${example}`,
      why: `as in ${example}`,
    });
  }
  const resize = /(?:Resize|RandomResizedCrop|CenterCrop)\s*\(\s*\(?\s*(\d+)/.exec(code);
  for (const [pattern, shape] of DATASETS) {
    const found = pattern.exec(code);
    if (!found) continue;
    const size = resize ? Number(resize[1]) : shape[1]!;
    const channels = /Grayscale/.test(code) ? 1 : shape[0]!;
    const dataset = `${found[0]}${resize ? `, resized to ${size}` : ''}`;
    hints.push({
      shape: [channels, size, size],
      holds: `images from ${dataset}`,
      why: `from ${dataset}`,
    });
  }
  return hints;
}

/** Image sizes to try, for a model whose code does not say. */
function commonSizes(first: NetworkLayer, channels: number): number[] {
  const sizes = [32, 64, 96, 128, 224, 227, 256, 299, 28, 48, 16, 20];
  // A wide first window with a stride is made for photos, and one channel for digits.
  const photos = first.kind === 'conv' && first.kernel >= 7 && (first.stride ?? 1) > 1;
  const likely = photos ? [224, 227] : channels === 1 ? [28] : [];
  return [...new Set([...likely, ...sizes])];
}

/** Puts an input in front of the layers, in a shape that every stated size agrees with. */
function withInput(
  layers: NetworkLayer[],
  expects: ReadonlyMap<NetworkLayer, number>,
  hints: readonly Hint[],
): { spec: NetworkSpec; note: string | null } {
  const first = layers[0]!;
  if (first.kind === 'embedding') return { spec: { layers }, note: null };
  const reads = expects.get(first);
  const candidates: Hint[] = [...hints];
  if (first.kind !== 'conv' && reads !== undefined) {
    candidates.push({
      shape: [reads],
      holds: `${reads} values`,
      why: `which is what ${first.name} reads`,
    });
  }
  const channels = first.kind === 'conv' ? (reads ?? 3) : 3;
  for (const size of commonSizes(first, channels)) {
    candidates.push({
      shape: [channels, size, size],
      holds: `${size} × ${size} values in ${channels} ${channels === 1 ? 'map' : 'maps'}`,
      why: 'a size that fits the layers',
    });
  }
  let fallback: { spec: NetworkSpec; hint: Hint } | null = null;
  const sizeOf = ({ shape }: Hint) => formatShape(shape) + (shape.length > 1 ? '' : ' values');
  for (const hint of candidates) {
    const input: NetworkLayer = {
      kind: 'input',
      name: 'input',
      shape: hint.shape,
      description: hint.holds,
    };
    const spec: NetworkSpec = { layers: [input, ...layers] };
    fallback ??= { spec, hint };
    let analysis;
    try {
      analysis = analyzeNetwork(spec);
    } catch {
      continue;
    }
    if (fallback.spec !== spec && !works(fallback.spec)) fallback = { spec, hint };
    const fits = analysis.layers.every(({ layer, input: given, sequence }) => {
      const expected = expects.get(layer);
      if (expected === undefined || !given) return true;
      if (layer.kind === 'conv' || (layer.kind === 'norm' && layer.op === 'batch')) {
        return given[0] === expected;
      }
      return expected === (sequence ? given[given.length - 1] : given.reduce((a, b) => a * b, 1));
    });
    if (fits) return { spec, note: `The input is ${sizeOf(hint)}, ${hint.why}.` };
  }
  const { spec, hint } = fallback!;
  return {
    spec,
    note: `No input size fits every layer. The input is drawn as ${sizeOf(hint)}.`,
  };
}

function works(spec: NetworkSpec): boolean {
  try {
    analyzeNetwork(spec);
    return true;
  } catch {
    return false;
  }
}

/** Reads one model of the file into a network. */
function readModel(
  reader: ModelReader,
  model: ModuleValue,
  className: string,
  hints: readonly Hint[],
  causal: boolean,
): NetworkModel {
  const { layers, expects, notes, parameters, drawn } = readNetwork(reader, model, causal);
  const found = { kind: 'network', className, notes } as const;
  if (!layers.length) {
    return { ...found, spec: null, error: 'It has no layers TrainLoss can read.' };
  }
  const { spec, note } = withInput(layers, expects, hints);
  if (note) notes.unshift(note);
  let analysis;
  try {
    analysis = analyzeNetwork(spec);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return { ...found, spec, error: `${message}.` };
  }
  if (drawn < 0.5) {
    const all = parameters === null ? 'layers' : `${count(parameters)} parameters`;
    return { ...found, spec, error: `TrainLoss can draw less than half of its ${all}.` };
  }
  const shown = pytorchParameterCount(networkParameters(spec, analysis));
  if (parameters !== null && shown !== parameters) {
    notes.push(
      `The model in the code has ${count(parameters)} parameters. As drawn, it has ${count(shown)}.`,
    );
  } else if (shown !== analysis.total) {
    // As in papers, a recurrent layer has one bias for each gate. PyTorch keeps two.
    notes.push(
      `PyTorch counts ${count(shown)} parameters, since its recurrent layers keep a second set of biases.`,
    );
  }
  return { ...found, spec, error: null };
}

const TORCHVISION: [RegExp, string][] = [
  [/((?:\w+\.)*resnet50)\s*\(/, 'resnet-50'],
  [/((?:\w+\.)*vgg16(?:_bn)?)\s*\(/, 'vgg-16'],
  [/((?:\w+\.)*alexnet)\s*\(/, 'alexnet'],
];

/** Signs that a model hides the words that come later, as language models do. */
const CAUSAL = /\b(?:tril|triu|is_causal\s*=\s*True|generate_square_subsequent_mask|causal\w*)\b/;

/** Every model the code defines or loads. */
export function findModels(source: string): FoundModel[] {
  const reader = new ModelReader();
  reader.file(parsePython(source));
  const hints = inputHints(source);
  const causal = CAUSAL.test(source);
  const found: FoundModel[] = [];
  for (const [of, module] of reader.models()) {
    const model = readModel(reader, module, of.name, hints, causal);
    // A block of another model needs layers of its own to be worth a view.
    if (!reader.isPart(of) || (model.spec?.layers.length ?? 0) > 2) found.push(model);
  }
  const code = source.replace(/("[^"\n]*"|'[^'\n]*')|#.*/g, '$1');
  for (const [pattern, id] of TORCHVISION) {
    const match = pattern.exec(code);
    if (match) found.push({ kind: 'builtin', id, call: match[1]! });
  }
  for (const match of code.matchAll(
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
