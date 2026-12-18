import { classifyTensor, type ArchitectureSpec } from '@trainloss/models';
import type { ModelInfo } from '@shared/models';
import { decodeFloat32 } from '../../lib/binary';
import { callEngine } from '../../state/engine';
import { engineSource } from './weights';

export interface TraceToken {
  id: number;
  piece: string;
  text: string;
  start: number | null;
  end: number | null;
  special: boolean;
}

export interface TokenizerTrace {
  model: string;
  vocabSize: number;
  normalized: string | null;
  preTokens: { text: string; start: number; end: number }[] | null;
  tokens: TraceToken[];
  merges: string[][][] | null;
}

export async function traceText(info: ModelInfo, text: string): Promise<TokenizerTrace> {
  const source = engineSource(info);
  if (!source) throw new Error('This model has no tokenizer to read');
  return callEngine<TokenizerTrace>('tokenizer.trace', { source, text });
}

/** Reads the embedding rows of the given token IDs from the checkpoint. */
export async function loadEmbeddings(
  spec: ArchitectureSpec,
  info: ModelInfo,
  ids: number[],
): Promise<Float32Array[]> {
  const source = engineSource(info);
  const table = info.tensors.find((tensor) => {
    const role = classifyTensor(tensor.name, spec);
    return role.role === 'token' && !role.isBias && tensor.shape.length === 2;
  });
  if (!source || !table) throw new Error('The checkpoint has no token embedding table');
  const result = await callEngine<{ count: number; width: number; data: string }>('weights.rows', {
    source,
    file: table.file,
    name: table.name,
    indices: ids,
  });
  const values = decodeFloat32(result.data);
  return ids.map((_, row) => values.subarray(row * result.width, (row + 1) * result.width));
}

/** The pre-token that contains a token, by character offset. */
export function preTokenIndex(trace: TokenizerTrace, token: TraceToken): number | null {
  if (!trace.preTokens || token.start === null) return null;
  const index = trace.preTokens.findIndex(
    (entry) => token.start! >= entry.start && token.start! < entry.end,
  );
  return index === -1 ? null : index;
}

/**
 * Each pre-token as the text it covers. Byte-level tokenizers name pre-tokens in their own
 * alphabet (a space is Ġ, “ is âĢľ), so the readable text comes from the offsets, which count
 * characters (code points) of the normalized text.
 */
export function preTokenTexts(trace: TokenizerTrace): string[] | null {
  if (!trace.preTokens) return null;
  const characters = trace.normalized === null ? null : Array.from(trace.normalized);
  return trace.preTokens.map((entry) =>
    characters && entry.end <= characters.length
      ? characters.slice(entry.start, entry.end).join('')
      : entry.text,
  );
}

/** UTF-8 bytes of a string as hex pairs. */
export function utf8Hex(text: string): string {
  return Array.from(new TextEncoder().encode(text), (byte) =>
    byte.toString(16).padStart(2, '0'),
  ).join(' ');
}
