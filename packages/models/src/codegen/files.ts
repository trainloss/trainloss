/**
 * The files a notebook reads next to it: an input as a NumPy array and weights as
 * safetensors, both written and read without any library.
 */

/** A float32 NumPy array file (.npy, version 1.0). */
export function npyBytes(shape: readonly number[], values: Float32Array): Uint8Array {
  const dims = shape.length === 1 ? `${shape[0]},` : shape.join(', ');
  let header = `{'descr': '<f4', 'fortran_order': False, 'shape': (${dims}), }`;
  // The magic string, version and length take 10 bytes; the header ends with a newline
  // and pads the whole preamble to a multiple of 64 bytes.
  const total = Math.ceil((10 + header.length + 1) / 64) * 64;
  header = header.padEnd(total - 10 - 1, ' ') + '\n';
  const bytes = new Uint8Array(total + values.length * 4);
  bytes.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0);
  new DataView(bytes.buffer).setUint16(8, header.length, true);
  for (let i = 0; i < header.length; i += 1) bytes[10 + i] = header.charCodeAt(i);
  const data = new DataView(bytes.buffer, total);
  values.forEach((value, index) => data.setFloat32(index * 4, value, true));
  return bytes;
}

export interface NamedTensor {
  shape: readonly number[];
  values: Float32Array;
}

/** A safetensors file holding float32 tensors, in key order. */
export function safetensorsBytes(
  tensors: ReadonlyMap<string, NamedTensor>,
  /** Text stored in the header, such as how the weights were trained. */
  metadata?: Record<string, string>,
): Uint8Array {
  const header: Record<string, unknown> = metadata ? { __metadata__: metadata } : {};
  let offset = 0;
  const keys = [...tensors.keys()].sort();
  for (const key of keys) {
    const tensor = tensors.get(key)!;
    const size = tensor.values.length * 4;
    header[key] = { dtype: 'F32', shape: tensor.shape, data_offsets: [offset, offset + size] };
    offset += size;
  }
  let json = JSON.stringify(header);
  // Pad the header with spaces so the data starts on an 8-byte boundary.
  json = json.padEnd(Math.ceil(json.length / 8) * 8, ' ');
  const encoded = new TextEncoder().encode(json);
  const bytes = new Uint8Array(8 + encoded.length + offset);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(0, BigInt(encoded.length), true);
  bytes.set(encoded, 8);
  let at = 8 + encoded.length;
  for (const key of keys) {
    const values = tensors.get(key)!.values;
    for (let i = 0; i < values.length; i += 1) view.setFloat32(at + i * 4, values[i]!, true);
    at += values.length * 4;
  }
  return bytes;
}

/** Reads float32, float16 and bfloat16 tensors from a safetensors file as float32. */
export function readSafetensors(buffer: ArrayBuffer): Map<string, NamedTensor> {
  const view = new DataView(buffer);
  const length = Number(view.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, length))) as Record<
    string,
    { dtype: string; shape: number[]; data_offsets: [number, number] }
  >;
  const start = 8 + length;
  const tensors = new Map<string, NamedTensor>();
  for (const [key, entry] of Object.entries(header)) {
    if (key === '__metadata__') continue;
    const [begin, end] = entry.data_offsets;
    const count = entry.shape.reduce((total, size) => total * size, 1);
    const values = new Float32Array(count);
    const at = start + begin;
    if (entry.dtype === 'F32') {
      for (let i = 0; i < count; i += 1) values[i] = view.getFloat32(at + i * 4, true);
    } else if (entry.dtype === 'BF16') {
      const scratch = new DataView(new ArrayBuffer(4));
      for (let i = 0; i < count; i += 1) {
        scratch.setUint32(0, view.getUint16(at + i * 2, true) << 16);
        values[i] = scratch.getFloat32(0);
      }
    } else if (entry.dtype === 'F16') {
      for (let i = 0; i < count; i += 1) values[i] = halfToFloat(view.getUint16(at + i * 2, true));
    } else
      throw new Error(`${key} is stored as ${entry.dtype}, which TrainLoss does not read here`);
    if (end - begin < count * (entry.dtype === 'F32' ? 4 : 2))
      throw new Error(`${key} is truncated`);
    tensors.set(key, { shape: entry.shape, values });
  }
  return tensors;
}

function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 31) return fraction ? NaN : sign * Infinity;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

/** The `__metadata__` strings of a safetensors file, if it has any. */
export function safetensorsMetadata(buffer: ArrayBuffer): Record<string, string> | null {
  const length = Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, length))) as Record<
    string,
    unknown
  >;
  const metadata = header['__metadata__'];
  return metadata && typeof metadata === 'object' ? (metadata as Record<string, string>) : null;
}
