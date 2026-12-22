import type { ArchitectureSpec } from '@trainloss/models';
import { useEffect, useState } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage } from '../../lib/bridge';
import { missingPackagesOf } from '../../state/engine';
import { useTabState } from '../../state/tab-memory';
import { loadEmbeddings, traceText, type TokenizerTrace } from './tokenizer';
import type { TokenizerState } from './TokenizerSection';

interface TraceResult {
  trace: TokenizerTrace | null;
  error: string | null;
  missingPackages: string[];
}

const EMPTY: TraceResult = { trace: null, error: null, missingPackages: [] };

/** Traces the text as the user types and loads the selected token's embedding. */
export function useTokenizer(info: ModelInfo | null, spec: ArchitectureSpec | null) {
  const [text, setTextState] = useTabState('text', '');
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<TraceResult>(EMPTY);
  const [selected, setSelected] = useState<number | null>(null);
  const [embedding, setEmbedding] = useState<{ id: number; vector: Float32Array } | null>(null);

  const setText = (value: string) => {
    setTextState(value);
    if (!value) {
      setResult(EMPTY);
      setSelected(null);
    }
  };

  useEffect(() => {
    if (!info || !text) return;
    let cancelled = false;
    const timer = setTimeout(() => {
      traceText(info, text).then(
        (trace) => {
          if (cancelled) return;
          setResult({ trace, error: null, missingPackages: [] });
          setSelected(null);
        },
        (error: unknown) => {
          if (cancelled) return;
          setResult({
            trace: null,
            error: errorMessage(error),
            missingPackages: missingPackagesOf(error),
          });
        },
      );
    }, 250);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [info, text, attempt]);

  const token = selected !== null ? result.trace?.tokens[selected] : undefined;
  useEffect(() => {
    if (!info || !spec || !token) return;
    let cancelled = false;
    loadEmbeddings(spec, info, [token.id]).then(
      ([vector]) => {
        if (!cancelled && vector) setEmbedding({ id: token.id, vector });
      },
      () => {
        if (!cancelled) setEmbedding(null);
      },
    );
    return () => {
      cancelled = true;
    };
  }, [info, spec, token]);

  const vector = embedding && token && embedding.id === token.id ? embedding.vector : null;
  let norm: number | null = null;
  if (vector) {
    let squares = 0;
    for (const value of vector) squares += value * value;
    norm = Math.sqrt(squares);
  }

  const state: TokenizerState = {
    text,
    trace: result.trace,
    error: result.error,
    missingPackages: result.missingPackages,
    selected,
    embeddingNorm: norm,
  };
  return {
    state,
    vector,
    setText,
    select: setSelected,
    retry: () => setAttempt((value) => value + 1),
  };
}
