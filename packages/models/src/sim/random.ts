/**
 * Deterministic numbers for untrained weights. Each value comes from a hash of its
 * tensor's seed and its index, so any weight can be made on request without storing the
 * tensor: a 100-million-weight layer costs nothing until it is used.
 */

/** A 32-bit integer hash with good mixing (lowbias32). */
export function hash32(value: number): number {
  let x = value >>> 0;
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

/** FNV-1a hash of a string, used to give each tensor its own seed. */
export function seedOf(text: string): number {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

const TWO_32 = 4294967296;
const SQRT3 = Math.sqrt(3);

/** Uniform in [0, 1) for one index of a seeded stream. */
export function unit(seed: number, index: number): number {
  return hash32((index + Math.imul(seed, 0x9e3779b9)) ^ seed) / TWO_32;
}

/** Uniform in [-1, 1) scaled so the values have the given standard deviation. */
export function spread(seed: number, index: number, std: number): number {
  return (unit(seed, index) * 2 - 1) * std * SQRT3;
}

/** Fills `out` with seeded values for indices `start` onward. */
export function fillSpread(seed: number, start: number, std: number, out: Float32Array): void {
  // Uniform values in [-a, a) have variance a² / 3.
  const scale = std * 2 * SQRT3;
  for (let index = 0; index < out.length; index += 1) {
    out[index] = (unit(seed, start + index) - 0.5) * scale;
  }
}
