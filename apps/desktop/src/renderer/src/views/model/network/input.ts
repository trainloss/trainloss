import {
  digitTensor,
  drawStrokes,
  imageTensor,
  photocellTensor,
  renderScene,
  sentenceInput,
  unit,
  windowTensor,
  type DemoPreset,
  type NetworkDemo,
  type NetworkSpec,
  type PassInput,
  type Stroke,
} from '@trainloss/models';

/** What the reader has put into the input panel. */
export type InputValue =
  | { kind: 'strokes'; strokes: Stroke[] }
  | { kind: 'grid'; size: number; cells: Float32Array }
  | { kind: 'image'; size: number; rgb: Float32Array }
  | { kind: 'text'; text: string; target: string; position: number }
  | { kind: 'vector'; seed: number };

export interface PreparedInput {
  input: PassInput;
  /** Letters in the window, for NETtalk-style networks. */
  letters: string[] | null;
}

const DRAW_SIZE = 112;

export function inputShape(spec: NetworkSpec): number[] | null {
  const first = spec.layers[0];
  return first?.kind === 'input' ? first.shape : null;
}

/** The value a preset puts into the panel for this network. */
export function presetValue(preset: DemoPreset, demo: NetworkDemo, spec: NetworkSpec): InputValue {
  const shape = inputShape(spec);
  if (preset.kind === 'strokes') {
    if (demo.input.kind === 'photocells' && shape) {
      const size = shape[1]!;
      return { kind: 'grid', size, cells: photocellTensor(preset.strokes, shape).data };
    }
    return { kind: 'strokes', strokes: preset.strokes.map((stroke) => stroke.slice()) };
  }
  if (preset.kind === 'scene') {
    const size = shape?.[1] ?? 224;
    return { kind: 'image', size, rgb: renderScene(preset.scene, size) };
  }
  return { kind: 'text', text: preset.text, target: preset.target ?? '', position: 0 };
}

/** The input a demo starts with: its first preset. */
export function firstValue(demo: NetworkDemo, spec: NetworkSpec): InputValue {
  const preset = demo.presets[0];
  if (preset) return presetValue(preset, demo, spec);
  if (demo.input.kind === 'vector') return { kind: 'vector', seed: 1 };
  return { kind: 'text', text: '', target: '', position: 0 };
}

/** Turns the panel's value into what the network reads. */
export function prepareInput(
  demo: NetworkDemo,
  spec: NetworkSpec,
  value: InputValue,
): PreparedInput {
  const shape = inputShape(spec);
  switch (demo.input.kind) {
    case 'digit': {
      if (!shape) throw new Error('This network has no image input');
      if (value.kind === 'grid') {
        return {
          input: { kind: 'tensor', tensor: { shape: shape.slice(), data: value.cells.slice() } },
          letters: null,
        };
      }
      if (value.kind !== 'strokes') throw new Error('Draw a digit');
      const { low, high } = demo.input;
      const tensor = digitTensor(
        drawStrokes(value.strokes, DRAW_SIZE),
        DRAW_SIZE,
        shape,
        low,
        high,
      );
      return { input: { kind: 'tensor', tensor }, letters: null };
    }
    case 'photocells': {
      if (!shape) throw new Error('This network has no image input');
      if (value.kind === 'strokes') {
        return {
          input: { kind: 'tensor', tensor: photocellTensor(value.strokes, shape) },
          letters: null,
        };
      }
      if (value.kind !== 'grid' || value.size !== shape[1]) throw new Error('Paint the photocells');
      return {
        input: { kind: 'tensor', tensor: { shape: shape.slice(), data: value.cells.slice() } },
        letters: null,
      };
    }
    case 'image': {
      if (!shape) throw new Error('This network has no image input');
      if (value.kind !== 'image') throw new Error('Pick a picture');
      if (value.size !== shape[1] || shape[1] !== shape[2]) {
        throw new Error(
          `The picture is ${value.size} × ${value.size}, but the network reads ${shape[1]} × ${shape[2]}`,
        );
      }
      return { input: { kind: 'tensor', tensor: imageTensor(value.rgb, shape) }, letters: null };
    }
    case 'letters': {
      if (!shape) throw new Error('This network has no input layer');
      if (value.kind !== 'text') throw new Error('Type some text');
      const text = value.text || ' ';
      const position = Math.min(Math.max(0, value.position), text.length - 1);
      const { tensor, letters } = windowTensor(text, position, shape);
      return { input: { kind: 'tensor', tensor }, letters };
    }
    case 'sentences': {
      if (value.kind !== 'text') throw new Error('Type a sentence');
      return {
        input: sentenceInput(spec, value.text, value.target, demo.input.reverseSource),
        letters: null,
      };
    }
    case 'vector': {
      if (!shape) throw new Error('This network has no input layer');
      const seed = value.kind === 'vector' ? value.seed : 1;
      const size = shape.reduce((total, size) => total * size, 1);
      const data = Float32Array.from({ length: size }, (_, index) => unit(seed, index) * 2 - 1);
      return { input: { kind: 'tensor', tensor: { shape: shape.slice(), data } }, letters: null };
    }
  }
}

/** A short key that changes when the value does, for rerunning the pass. */
export function valueKey(value: InputValue): string {
  switch (value.kind) {
    case 'strokes':
      return `s:${value.strokes.length}:${value.strokes.map((stroke) => stroke.map(([x, y]) => `${x.toFixed(3)},${y.toFixed(3)}`).join(';')).join('|')}`;
    case 'grid':
      return `g:${value.size}:${Array.from(value.cells, (cell) => (cell > 0.5 ? 1 : 0)).join('')}`;
    case 'image': {
      // Sampled pixels are enough to tell pictures apart.
      let hash = 0;
      for (let i = 0; i < value.rgb.length; i += 97)
        hash = (hash * 31 + Math.round(value.rgb[i]! * 255)) | 0;
      return `i:${value.size}:${hash}:${value.rgb.length}`;
    }
    case 'text':
      return `t:${value.text}\u0000${value.target}\u0000${value.position}`;
    case 'vector':
      return `v:${value.seed}`;
  }
}

/** The family saved inputs belong to, so they are offered to networks that read the same. */
export function inputFamily(demo: NetworkDemo, spec: NetworkSpec): string {
  const shape = inputShape(spec);
  switch (demo.input.kind) {
    case 'digit':
      return 'digit';
    case 'photocells':
      return `photocells-${shape?.[1] ?? 0}`;
    case 'image':
      return `image-${shape?.[1] ?? 0}`;
    case 'letters':
      return 'letters';
    case 'sentences':
      return demo.input.target ? 'sentence-pair' : 'sentence';
    case 'vector':
      return 'vector';
  }
}
