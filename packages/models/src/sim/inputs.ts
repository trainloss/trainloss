/**
 * Inputs for the pass: drawings turned into the pixels a network reads, simple pictures,
 * letter windows and word IDs. Everything is computed here without a canvas, so the app,
 * the tests and the notebooks prepare inputs the same way.
 */

/** A pen stroke: points in a unit square, x to the right and y down. */
export type Stroke = readonly (readonly [number, number])[];

function distanceToSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number) {
  const dx = bx - ax;
  const dy = by - ay;
  const length = dx * dx + dy * dy;
  const t = length ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / length)) : 0;
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

/**
 * Draws strokes into a size × size grid with a round pen of `radius` pixels, with soft
 * edges. Values run from 0 (paper) to 1 (ink).
 */
export function rasterize(strokes: readonly Stroke[], size: number, radius: number): Float32Array {
  const image = new Float32Array(size * size);
  for (const stroke of strokes) {
    const points = stroke.map(([x, y]) => [x * size, y * size] as const);
    for (let index = 0; index < points.length; index += 1) {
      const [ax, ay] = points[index]!;
      const [bx, by] = points[Math.min(index + 1, points.length - 1)]!;
      const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - radius - 1));
      const x1 = Math.min(size - 1, Math.ceil(Math.max(ax, bx) + radius + 1));
      const y0 = Math.max(0, Math.floor(Math.min(ay, by) - radius - 1));
      const y1 = Math.min(size - 1, Math.ceil(Math.max(ay, by) + radius + 1));
      for (let y = y0; y <= y1; y += 1) {
        for (let x = x0; x <= x1; x += 1) {
          const distance = distanceToSegment(x + 0.5, y + 0.5, ax, ay, bx, by);
          const ink = Math.max(0, Math.min(1, radius + 0.5 - distance));
          if (ink > image[y * size + x]!) image[y * size + x] = ink;
        }
      }
      if (points.length === 1) break;
    }
  }
  return image;
}

/** Average of `source` over the square [x0, x1) × [y0, y1), with partial pixels weighted. */
function boxAverage(
  source: Float32Array,
  size: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
) {
  let sum = 0;
  let area = 0;
  for (let y = Math.max(0, Math.floor(y0)); y < Math.min(size, Math.ceil(y1)); y += 1) {
    const wy = Math.min(y + 1, y1) - Math.max(y, y0);
    if (wy <= 0) continue;
    for (let x = Math.max(0, Math.floor(x0)); x < Math.min(size, Math.ceil(x1)); x += 1) {
      const wx = Math.min(x + 1, x1) - Math.max(x, x0);
      if (wx <= 0) continue;
      sum += source[y * size + x]! * wx * wy;
      area += wx * wy;
    }
  }
  const full = (x1 - x0) * (y1 - y0);
  return full > 0 ? sum / full : area;
}

/** Places the source square into a target square: target = (source - origin) * scale + offset. */
function place(
  source: Float32Array,
  size: number,
  target: number,
  scale: number,
  originX: number,
  originY: number,
  offsetX: number,
  offsetY: number,
): Float32Array {
  const out = new Float32Array(target * target);
  for (let ty = 0; ty < target; ty += 1) {
    for (let tx = 0; tx < target; tx += 1) {
      const sx0 = originX + (tx - offsetX) / scale;
      const sy0 = originY + (ty - offsetY) / scale;
      out[ty * target + tx] = boxAverage(source, size, sx0, sy0, sx0 + 1 / scale, sy0 + 1 / scale);
    }
  }
  return out;
}

/**
 * Prepares a drawing the way MNIST prepared its digits: the ink is scaled to fit a
 * 20 × 20 box and placed in a 28 × 28 image with its center of mass in the middle.
 */
export function centerDigit(image: Float32Array, size: number): Float32Array {
  let x0 = size;
  let y0 = size;
  let x1 = -1;
  let y1 = -1;
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      if (image[y * size + x]! > 0.05) {
        x0 = Math.min(x0, x);
        y0 = Math.min(y0, y);
        x1 = Math.max(x1, x);
        y1 = Math.max(y1, y);
      }
    }
  }
  if (x1 < 0) return new Float32Array(28 * 28);
  const width = x1 - x0 + 1;
  const height = y1 - y0 + 1;
  const scale = 20 / Math.max(width, height);
  const offsetX = (28 - width * scale) / 2;
  const offsetY = (28 - height * scale) / 2;
  const first = place(image, size, 28, scale, x0, y0, offsetX, offsetY);
  let mass = 0;
  let cx = 0;
  let cy = 0;
  for (let y = 0; y < 28; y += 1) {
    for (let x = 0; x < 28; x += 1) {
      const value = first[y * 28 + x]!;
      mass += value;
      cx += (x + 0.5) * value;
      cy += (y + 0.5) * value;
    }
  }
  if (!mass) return first;
  const shiftX = 14 - cx / mass;
  const shiftY = 14 - cy / mass;
  return place(image, size, 28, scale, x0, y0, offsetX + shiftX, offsetY + shiftY);
}

/** PyTorch's adaptive average pooling of a square image to `target` × `target`. */
export function adaptiveAverage(image: Float32Array, size: number, target: number): Float32Array {
  const out = new Float32Array(target * target);
  const bounds = (index: number) =>
    [Math.floor((index * size) / target), Math.ceil(((index + 1) * size) / target)] as const;
  for (let ty = 0; ty < target; ty += 1) {
    const [ys, ye] = bounds(ty);
    for (let tx = 0; tx < target; tx += 1) {
      const [xs, xe] = bounds(tx);
      let sum = 0;
      for (let y = ys; y < ye; y += 1) for (let x = xs; x < xe; x += 1) sum += image[y * size + x]!;
      out[ty * target + tx] = sum / ((ye - ys) * (xe - xs));
    }
  }
  return out;
}

/** Adds `padding` pixels of `value` around a square image. */
export function padImage(
  image: Float32Array,
  size: number,
  padding: number,
  value = 0,
): Float32Array {
  const target = size + 2 * padding;
  const out = new Float32Array(target * target).fill(value);
  for (let y = 0; y < size; y += 1) {
    out.set(image.subarray(y * size, (y + 1) * size), (y + padding) * target + padding);
  }
  return out;
}

function arc(
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  from: number,
  to: number,
  steps = 24,
): Stroke {
  return Array.from({ length: steps + 1 }, (_, index) => {
    const angle = ((from + ((to - from) * index) / steps) * Math.PI) / 180;
    return [cx + rx * Math.cos(angle), cy + ry * Math.sin(angle)] as const;
  });
}

/** Handwritten-style digits, one list of strokes each. */
export const DIGIT_STROKES: readonly (readonly Stroke[])[] = [
  [arc(0.5, 0.5, 0.25, 0.38, 0, 360, 36)],
  [
    [
      [0.38, 0.27],
      [0.52, 0.12],
      [0.52, 0.88],
    ],
  ],
  [
    [
      [0.27, 0.32],
      [0.33, 0.18],
      [0.5, 0.12],
      [0.67, 0.18],
      [0.73, 0.32],
      [0.68, 0.45],
      [0.25, 0.85],
      [0.78, 0.85],
    ],
  ],
  [
    [
      [0.28, 0.18],
      [0.5, 0.12],
      [0.7, 0.2],
      [0.72, 0.33],
      [0.6, 0.45],
      [0.45, 0.48],
      [0.6, 0.51],
      [0.74, 0.62],
      [0.72, 0.78],
      [0.55, 0.88],
      [0.3, 0.84],
    ],
  ],
  [
    [
      [0.64, 0.88],
      [0.64, 0.12],
      [0.22, 0.62],
      [0.8, 0.62],
    ],
  ],
  [
    [
      [0.72, 0.14],
      [0.32, 0.14],
      [0.28, 0.47],
      [0.5, 0.42],
      [0.7, 0.52],
      [0.74, 0.7],
      [0.62, 0.86],
      [0.42, 0.88],
      [0.26, 0.8],
    ],
  ],
  [
    [
      [0.66, 0.14],
      [0.45, 0.25],
      [0.3, 0.5],
      [0.28, 0.7],
      [0.38, 0.86],
      [0.55, 0.88],
      [0.7, 0.76],
      [0.7, 0.6],
      [0.55, 0.5],
      [0.38, 0.55],
      [0.3, 0.68],
    ],
  ],
  [
    [
      [0.24, 0.14],
      [0.76, 0.14],
      [0.42, 0.88],
    ],
  ],
  [arc(0.5, 0.3, 0.17, 0.17, 0, 360, 28), arc(0.5, 0.67, 0.21, 0.21, 0, 360, 32)],
  [
    arc(0.48, 0.33, 0.2, 0.2, 0, 360, 30),
    [
      [0.68, 0.35],
      [0.62, 0.88],
    ],
  ],
];

/** The letters the Mark I perceptron demo learns, with strokes for each. */
export const PERCEPTRON_LETTERS = ['A', 'C', 'E', 'H', 'L', 'O', 'T', 'X'] as const;

export const LETTER_STROKES: readonly (readonly Stroke[])[] = [
  [
    [
      [0.2, 0.85],
      [0.5, 0.15],
      [0.8, 0.85],
    ],
    [
      [0.33, 0.58],
      [0.67, 0.58],
    ],
  ],
  [arc(0.55, 0.5, 0.32, 0.36, 45, 315, 28)],
  [
    [
      [0.75, 0.15],
      [0.27, 0.15],
      [0.27, 0.85],
      [0.75, 0.85],
    ],
    [
      [0.27, 0.5],
      [0.65, 0.5],
    ],
  ],
  [
    [
      [0.25, 0.15],
      [0.25, 0.85],
    ],
    [
      [0.75, 0.15],
      [0.75, 0.85],
    ],
    [
      [0.25, 0.5],
      [0.75, 0.5],
    ],
  ],
  [
    [
      [0.3, 0.15],
      [0.3, 0.85],
      [0.75, 0.85],
    ],
  ],
  [arc(0.5, 0.5, 0.3, 0.36, 0, 360, 32)],
  [
    [
      [0.2, 0.15],
      [0.8, 0.15],
    ],
    [
      [0.5, 0.15],
      [0.5, 0.85],
    ],
  ],
  [
    [
      [0.22, 0.15],
      [0.78, 0.85],
    ],
    [
      [0.78, 0.15],
      [0.22, 0.85],
    ],
  ],
];

/** Moves, scales and turns strokes around the center of the square. */
export function transformStrokes(
  strokes: readonly Stroke[],
  dx: number,
  dy: number,
  scale: number,
  degrees: number,
): Stroke[] {
  const angle = (degrees * Math.PI) / 180;
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  return strokes.map((stroke) =>
    stroke.map(([x, y]) => {
      const ux = (x - 0.5) * scale;
      const uy = (y - 0.5) * scale;
      return [0.5 + ux * cos - uy * sin + dx, 0.5 + ux * sin + uy * cos + dy] as const;
    }),
  );
}

/** A 0/1 grid of photocells from strokes, as the Mark I's camera saw a card. */
export function photocells(strokes: readonly Stroke[], size: number, radius = 1.1): Float32Array {
  return rasterize(strokes, size, radius).map((value) => (value >= 0.5 ? 1 : 0));
}

/** A picture for networks that read color images: [3, size, size] values from 0 to 1. */
export type Scene = 'sunset' | 'shapes' | 'stripes' | 'checkerboard' | 'face';

export const SCENES: readonly { id: Scene; name: string }[] = [
  { id: 'shapes', name: 'Shapes' },
  { id: 'sunset', name: 'Sunset' },
  { id: 'face', name: 'Face' },
  { id: 'stripes', name: 'Stripes' },
  { id: 'checkerboard', name: 'Checkerboard' },
];

export function renderScene(scene: Scene, size: number): Float32Array {
  const out = new Float32Array(3 * size * size);
  const plane = size * size;
  const set = (x: number, y: number, [r, g, b]: readonly number[]) => {
    out[y * size + x] = r!;
    out[plane + y * size + x] = g!;
    out[2 * plane + y * size + x] = b!;
  };
  // Soft edges: blend toward the shape by how far inside it the pixel is.
  const mix = (a: readonly number[], b: readonly number[], t: number) =>
    a.map((value, index) => value + (b[index]! - value) * Math.max(0, Math.min(1, t)));
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const u = (x + 0.5) / size;
      const v = (y + 0.5) / size;
      const edge = 1.5 / size;
      let color: readonly number[];
      switch (scene) {
        case 'sunset': {
          color = mix([0.98, 0.62, 0.32], [0.2, 0.18, 0.45], 1 - v * 1.4);
          const sun = 0.16 - Math.hypot(u - 0.62, v - 0.42);
          color = mix(color, [1, 0.88, 0.35], sun / edge);
          const hill = v - (0.68 + 0.06 * Math.sin(u * 7.5));
          color = mix(color, [0.16, 0.42, 0.2], hill / edge);
          break;
        }
        case 'shapes': {
          color = [0.96, 0.96, 0.94];
          color = mix(color, [0.86, 0.18, 0.18], (0.17 - Math.hypot(u - 0.3, v - 0.32)) / edge);
          const square = Math.min(0.17 - Math.abs(u - 0.7), 0.17 - Math.abs(v - 0.32));
          color = mix(color, [0.16, 0.36, 0.86], square / edge);
          const triangle = Math.min(
            v - 0.55,
            0.88 - v - 0,
            0.3 - Math.abs(u - 0.5) - (0.88 - v) * 0.55,
          );
          color = mix(color, [0.18, 0.66, 0.3], triangle / edge);
          break;
        }
        case 'stripes': {
          const wave = Math.sin(((u + v) * 9 * Math.PI) / 1);
          color = mix([0.08, 0.08, 0.1], [0.95, 0.95, 0.92], wave * 3 + 0.5);
          break;
        }
        case 'checkerboard': {
          const cells = 7;
          const cx = Math.floor(u * cells);
          const cy = Math.floor(v * cells);
          color = (cx + cy) % 2 ? [0.1, 0.1, 0.12] : [0.95, 0.95, 0.93];
          break;
        }
        case 'face': {
          color = [0.55, 0.78, 0.95];
          const head = 0.36 - Math.hypot(u - 0.5, v - 0.5);
          color = mix(color, [0.98, 0.84, 0.3], head / edge);
          for (const eye of [0.38, 0.62]) {
            color = mix(color, [0.12, 0.1, 0.1], (0.045 - Math.hypot(u - eye, v - 0.42)) / edge);
          }
          const smile = 0.025 - Math.abs(Math.hypot(u - 0.5, v - 0.5) - 0.2);
          if (v > 0.55) color = mix(color, [0.5, 0.12, 0.12], smile / edge);
          break;
        }
      }
      set(x, y, color);
    }
  }
  return out;
}

/** ImageNet's channel means and standard deviations, which the image models expect. */
export const IMAGENET_MEAN = [0.485, 0.456, 0.406] as const;
export const IMAGENET_STD = [0.229, 0.224, 0.225] as const;

export function normalizeImage(rgb: Float32Array, size: number): Float32Array {
  const plane = size * size;
  return rgb.map((value, index) => {
    const channel = Math.floor(index / plane);
    return (value - IMAGENET_MEAN[channel]!) / IMAGENET_STD[channel]!;
  });
}

const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});

/** CRC-32 of a string's UTF-8 bytes, the same as Python's zlib.crc32. */
export function crc32(text: string): number {
  let crc = 0xffffffff;
  for (const byte of new TextEncoder().encode(text)) {
    crc = CRC_TABLE[(crc ^ byte) & 0xff]! ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/** Reserved IDs at the start of every vocabulary. */
export const SPECIAL_TOKENS = { pad: 0, start: 1, end: 2, unknown: 3 } as const;

/** Lowercase words and punctuation marks. */
export function words(sentence: string): string[] {
  return sentence.toLowerCase().match(/[\p{L}\p{N}']+|[^\s\p{L}\p{N}]/gu) ?? [];
}

/**
 * Word IDs made by hashing, since the original vocabularies are not published with the
 * papers. The same word always gets the same ID, and notebooks compute it the same way.
 */
export function wordIds(sentence: string, vocab: number): { ids: number[]; labels: string[] } {
  const list = words(sentence);
  return { ids: list.map((word) => 4 + (crc32(word) % (vocab - 4))), labels: list };
}

/** NETtalk's 29 input symbols: letters, then the word boundary, comma and period. */
export const NETTALK_SYMBOLS = 'abcdefghijklmnopqrstuvwxyz ,.';

/** One-hot code for the seven letters centered on `center`, padded with word boundaries. */
export function letterWindow(
  text: string,
  center: number,
  width = 7,
): { values: Float32Array; letters: string[] } {
  const symbols = NETTALK_SYMBOLS.length;
  const values = new Float32Array(width * symbols);
  const letters: string[] = [];
  const clean = text.toLowerCase();
  const half = Math.floor(width / 2);
  for (let slot = 0; slot < width; slot += 1) {
    const at = center - half + slot;
    const char = at >= 0 && at < clean.length ? clean[at]! : ' ';
    const index = NETTALK_SYMBOLS.indexOf(char);
    const symbol = index >= 0 ? index : NETTALK_SYMBOLS.indexOf(' ');
    values[slot * symbols + symbol] = 1;
    letters.push(NETTALK_SYMBOLS[symbol]!);
  }
  return { values, letters };
}
