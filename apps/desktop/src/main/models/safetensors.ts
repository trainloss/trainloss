import { open } from 'node:fs/promises';
import { DTYPE_BYTES } from '@shared/models';

/** The format allows headers up to 100 MB. */
export const MAX_HEADER_BYTES = 100 * 1024 * 1024;

export interface HeaderTensor {
  name: string;
  dtype: string;
  shape: number[];
  /** Byte range within the data section, which starts at `dataStart`. */
  offsets: [number, number];
}

export interface SafetensorsHeader {
  tensors: HeaderTensor[];
  metadata: Record<string, string> | null;
  dataStart: number;
}

/** Reads the little-endian header length from the first eight bytes. */
export function headerLength(prefix: Uint8Array): number {
  if (prefix.byteLength < 8) throw new Error('Not a safetensors file');
  const view = new DataView(prefix.buffer, prefix.byteOffset, 8);
  const length = view.getBigUint64(0, true);
  if (length === 0n || length > BigInt(MAX_HEADER_BYTES)) {
    throw new Error('Not a safetensors file');
  }
  return Number(length);
}

export function parseHeader(json: string, length: number): SafetensorsHeader {
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch {
    throw new Error('The safetensors header is not valid JSON');
  }
  if (!parsed || typeof parsed !== 'object') throw new Error('Not a safetensors file');

  let metadata: Record<string, string> | null = null;
  const tensors: HeaderTensor[] = [];
  for (const [name, value] of Object.entries(parsed as Record<string, unknown>)) {
    if (name === '__metadata__') {
      metadata = value as Record<string, string>;
      continue;
    }
    const entry = value as { dtype?: unknown; shape?: unknown; data_offsets?: unknown };
    const { dtype, shape, data_offsets: offsets } = entry;
    if (
      typeof dtype !== 'string' ||
      !(dtype in DTYPE_BYTES) ||
      !Array.isArray(shape) ||
      !shape.every((size) => Number.isInteger(size) && size >= 0) ||
      !Array.isArray(offsets) ||
      offsets.length !== 2
    ) {
      throw new Error(`Invalid entry for tensor ${name}`);
    }
    tensors.push({
      name,
      dtype,
      shape: shape as number[],
      offsets: [Number(offsets[0]), Number(offsets[1])],
    });
  }
  return { tensors, metadata, dataStart: 8 + length };
}

export async function readLocalHeader(path: string): Promise<SafetensorsHeader> {
  const handle = await open(path, 'r');
  try {
    const prefix = Buffer.alloc(8);
    await handle.read(prefix, 0, 8, 0);
    const length = headerLength(prefix);
    const header = Buffer.alloc(length);
    const { bytesRead } = await handle.read(header, 0, length, 8);
    if (bytesRead !== length) throw new Error('The safetensors header is truncated');
    return parseHeader(header.toString('utf8'), length);
  } finally {
    await handle.close();
  }
}
