import type { TrainingData } from '../codegen/notebook';
import type { NetworkSpec } from '../network';
import {
  adaptiveAverage,
  centerDigit,
  DIGIT_STROKES,
  LETTER_STROKES,
  letterWindow,
  normalizeImage,
  padImage,
  PERCEPTRON_LETTERS,
  photocells,
  rasterize,
  type Scene,
  type Stroke,
  wordIds,
} from './inputs';
import type { PassInput } from './run';

/**
 * What a pass starts from for each kind of network: the input the authors used where it
 * is simple to make and understand, and the presets offered for it.
 */

export type DemoInput =
  /** A drawn digit, prepared like MNIST and fitted to the network's input size. */
  | { kind: 'digit'; low: number; high: number }
  /** A grid of on/off photocells. */
  | { kind: 'photocells' }
  /** A color picture, normalized with ImageNet statistics. */
  | { kind: 'image' }
  /** A word or sentence read through a window of letters (NETtalk). */
  | { kind: 'letters' }
  /** A sentence, and for translation models its translation. */
  | { kind: 'sentences'; reverseSource: boolean; target: string | null }
  /** Values the reader sets, for networks that read a plain vector. */
  | { kind: 'vector' };

export type DemoPreset =
  | { kind: 'strokes'; name: string; strokes: readonly Stroke[] }
  | { kind: 'scene'; name: string; scene: Scene }
  | { kind: 'text'; name: string; text: string; target?: string };

export interface NetworkDemo {
  input: DemoInput;
  /** Names of the output units. */
  labels: string[] | null;
  /** Weights shipped with the app, by file name. */
  weights: string | null;
  training: TrainingData;
  presets: DemoPreset[];
  /** Why this input: what the authors used and what the app offers. */
  about: string;
}

const DIGITS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];

const digitPresets = (): DemoPreset[] =>
  [3, 7, 0, 2, 5, 8, 1, 4, 6, 9].map((digit) => ({
    kind: 'strokes',
    name: String(digit),
    strokes: DIGIT_STROKES[digit]!,
  }));

const scenePresets: DemoPreset[] = [
  { kind: 'scene', name: 'Shapes', scene: 'shapes' },
  { kind: 'scene', name: 'Sunset', scene: 'sunset' },
  { kind: 'scene', name: 'Face', scene: 'face' },
  { kind: 'scene', name: 'Stripes', scene: 'stripes' },
  { kind: 'scene', name: 'Checkerboard', scene: 'checkerboard' },
];

const DEMOS: Record<string, NetworkDemo> = {
  'mark-i-perceptron': {
    input: { kind: 'photocells' },
    labels: [...PERCEPTRON_LETTERS],
    weights: 'mark-i-perceptron.safetensors',
    training: { kind: 'custom' },
    presets: LETTER_STROKES.map((strokes, index) => ({
      kind: 'strokes',
      name: PERCEPTRON_LETTERS[index]!,
      strokes,
    })),
    about:
      'The Mark I read printed letters and shapes on cards through its 20 × 20 photocell camera. Here it reads letters you draw on the same grid, and its 8 response units stand for 8 letters.',
  },
  nettalk: {
    input: { kind: 'letters' },
    labels: null,
    weights: null,
    training: { kind: 'custom' },
    presets: [
      { kind: 'text', name: 'hello world', text: 'hello world' },
      { kind: 'text', name: 'phone', text: 'phone' },
      { kind: 'text', name: 'the cat', text: 'the cat sat' },
    ],
    about:
      'NETtalk read English text through a window of 7 letters and gave the sound of the middle one. Type a word and the window slides along it, one letter per pass.',
  },
  'lenet-1989': {
    input: { kind: 'digit', low: -1, high: 1 },
    labels: DIGITS,
    weights: 'lenet-1989.safetensors',
    training: { kind: 'mnist', size: 16, padding: 0, low: -1, high: 1 },
    presets: digitPresets(),
    about:
      'The 1989 network read zip code digits scaled to 16 × 16. Draw a digit; it is centered and scaled the way MNIST digits are, then averaged down to 16 × 16.',
  },
  'lenet-5': {
    input: { kind: 'digit', low: -0.1, high: 1.175 },
    labels: DIGITS,
    weights: 'lenet-5.safetensors',
    training: { kind: 'mnist', size: 32, padding: 2, low: -0.1, high: 1.175 },
    presets: digitPresets(),
    about:
      'LeNet-5 read MNIST digits centered in a 32 × 32 field, with the background at -0.1 and ink at 1.175 as in the paper. Draw a digit or pick one.',
  },
  alexnet: {
    input: { kind: 'image' },
    labels: null,
    weights: null,
    training: { kind: 'image-folder', size: 224 },
    presets: scenePresets,
    about:
      'AlexNet read ImageNet photos cropped to 224 × 224. ImageNet photos cannot ship with the app, so the presets are simple pictures whose edges and colors are easy to follow; you can also paint one or open an image file.',
  },
  'vgg-16': {
    input: { kind: 'image' },
    labels: null,
    weights: null,
    training: { kind: 'image-folder', size: 224 },
    presets: scenePresets,
    about:
      'VGG-16 read ImageNet photos cropped to 224 × 224. The presets are simple pictures; you can also paint one or open an image file.',
  },
  'resnet-50': {
    input: { kind: 'image' },
    labels: null,
    weights: null,
    training: { kind: 'image-folder', size: 224 },
    presets: scenePresets,
    about:
      'ResNet-50 read ImageNet photos cropped to 224 × 224. The presets are simple pictures; you can also paint one or open an image file.',
  },
  seq2seq: {
    input: { kind: 'sentences', reverseSource: true, target: 'French' },
    labels: null,
    weights: null,
    training: { kind: 'sentence-pairs' },
    presets: [
      { kind: 'text', name: 'The cat sleeps', text: 'the cat sleeps .', target: 'le chat dort .' },
      {
        kind: 'text',
        name: 'I see the house',
        text: 'i see the house .',
        target: 'je vois la maison .',
      },
      { kind: 'text', name: 'Good morning', text: 'good morning .', target: 'bonjour .' },
    ],
    about:
      'The paper translated English sentences into French and read each source sentence backwards. Give a sentence and its translation; the decoder reads the translation one word behind, as in training.',
  },
  transformer: {
    input: { kind: 'sentences', reverseSource: false, target: 'German' },
    labels: null,
    weights: null,
    training: { kind: 'sentence-pairs' },
    presets: [
      {
        kind: 'text',
        name: 'The cat sleeps',
        text: 'the cat sleeps .',
        target: 'die katze schläft .',
      },
      {
        kind: 'text',
        name: 'I see the house',
        text: 'i see the house .',
        target: 'ich sehe das haus .',
      },
      { kind: 'text', name: 'Good morning', text: 'good morning .', target: 'guten morgen .' },
    ],
    about:
      'The base Transformer translated English into German. Give a sentence and its translation; the decoder reads the translation one token behind, as in training.',
  },
};

/** The demo for a built-in network, or one chosen from the shape of any other network. */
export function demoFor(id: string | null, spec: NetworkSpec): NetworkDemo {
  const known = id ? DEMOS[id] : undefined;
  if (known) return known;
  const first = spec.layers[0];
  const last = spec.layers[spec.layers.length - 1];
  const classes = last?.kind === 'dense' && last.units === 10 ? DIGITS : null;
  if (first?.kind === 'input' && first.shape.length === 3) {
    if (first.shape[0] === 1) {
      return {
        input: { kind: 'digit', low: 0, high: 1 },
        labels: classes,
        weights: null,
        training: { kind: 'mnist', size: first.shape[1]!, padding: 0, low: 0, high: 1 },
        presets: digitPresets(),
        about: 'A one-channel image: draw on it, or pick a digit.',
      };
    }
    return {
      input: { kind: 'image' },
      labels: null,
      weights: null,
      training: { kind: 'image-folder', size: first.shape[1]! },
      presets: scenePresets,
      about: 'A color image: pick a picture, paint one or open an image file.',
    };
  }
  if (first?.kind === 'embedding') {
    const embeddings = spec.layers.filter((layer) => layer.kind === 'embedding').length;
    return {
      input: { kind: 'sentences', reverseSource: false, target: embeddings > 1 ? 'Target' : null },
      labels: null,
      weights: null,
      training: embeddings > 1 ? { kind: 'sentence-pairs' } : { kind: 'custom' },
      presets: [
        {
          kind: 'text',
          name: 'The cat sleeps',
          text: 'the cat sleeps .',
          target: 'le chat dort .',
        },
        { kind: 'text', name: 'Hello world', text: 'hello world', target: 'bonjour le monde' },
      ],
      about: 'Text becomes word IDs. Type a sentence.',
    };
  }
  return {
    input: { kind: 'vector' },
    labels: classes,
    weights: null,
    training: { kind: 'custom' },
    presets: [],
    about: 'A vector of values.',
  };
}

/** A drawing as a grayscale image, size × size. */
export function drawStrokes(strokes: readonly Stroke[], size = 112): Float32Array {
  return rasterize(strokes, size, size * 0.05);
}

/** A drawn digit as the network's input pixels. */
export function digitTensor(
  image: Float32Array,
  size: number,
  shape: readonly number[],
  low: number,
  high: number,
) {
  const [, height] = shape as [number, number, number];
  const centered = centerDigit(image, size);
  let pixels: Float32Array;
  if (height === 28) pixels = centered;
  else if (height > 28) pixels = padImage(centered, 28, Math.floor((height - 28) / 2));
  else pixels = adaptiveAverage(centered, 28, height);
  if (pixels.length !== height * height) pixels = adaptiveAverage(centered, 28, height);
  return { shape: shape.slice(), data: pixels.map((value) => low + value * (high - low)) };
}

/** Grid strokes for the photocell demo at the network's size. */
export function photocellTensor(strokes: readonly Stroke[], shape: readonly number[]) {
  const size = shape[1]!;
  return { shape: shape.slice(), data: photocells(strokes, size, Math.max(0.8, size / 18)) };
}

/** An RGB picture, already at the network's size, as normalized input. */
export function imageTensor(rgb: Float32Array, shape: readonly number[]) {
  return { shape: shape.slice(), data: normalizeImage(rgb, shape[1]!) };
}

/** A letter window for NETtalk-style networks. */
export function windowTensor(text: string, center: number, shape: readonly number[]) {
  const { values, letters } = letterWindow(text, center);
  if (values.length !== shape[0]) {
    throw new Error(`The window codes ${values.length} values, but the network reads ${shape[0]}`);
  }
  return { tensor: { shape: shape.slice(), data: values }, letters };
}

/** Token sequences for each embedding: the source, then the target with a start token. */
export function sentenceInput(
  spec: NetworkSpec,
  source: string,
  target: string,
  reverse: boolean,
): PassInput {
  const embeddings = spec.layers.filter((layer) => layer.kind === 'embedding');
  const sequences = embeddings.map((layer, index) => {
    if (layer.kind !== 'embedding') throw new Error('Expected an embedding');
    if (index === 0) {
      const made = wordIds(source, layer.vocab);
      if (!made.ids.length) throw new Error('Type a sentence');
      return reverse
        ? { ids: made.ids.slice().reverse(), labels: made.labels.slice().reverse() }
        : made;
    }
    const made = wordIds(target, layer.vocab);
    return { ids: [1, ...made.ids], labels: ['<s>', ...made.labels] };
  });
  return { kind: 'tokens', sequences };
}
