import { visibleText, type ElementTarget, type LayerNote } from '@trainloss/viz';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { ModelInfo } from '@shared/models';
import { errorMessage } from '../../lib/bridge';
import { callEngine, missingPackagesOf } from '../../state/engine';
import {
  headLevels,
  layerLevels,
  lensAt,
  lensNotes,
  loadAttention,
  runTrace,
  type HeadMetric,
  type InferenceTrace,
} from './inference';
import { engineSource } from './weights';

interface RunResult {
  trace: InferenceTrace | null;
  error: string | null;
  missingPackages: string[];
}

const EMPTY: RunResult = { trace: null, error: null, missingPackages: [] };

/** What the 3D view draws for a trace at the selected position. */
export interface InferenceView {
  metric: HeadMetric;
  headLevels: Map<number, Float32Array>;
  layerLevels: Float32Array;
  notes: LayerNote[] | null;
}

/**
 * Runs inference traces for a model and tracks the selected token and head. A head
 * selected in the 3D view loads its attention weights from the latest trace.
 */
export function useInference(info: ModelInfo | null, selected: ElementTarget | null) {
  const [text, setText] = useState('');
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<RunResult>(EMPTY);
  const [position, setPosition] = useState<number | null>(null);
  const [metric, setMetric] = useState<HeadMetric>('spread');
  const [attention, setAttention] = useState<{ key: string; values: Float32Array } | null>(null);

  // Closing the model frees it in the engine, if this view loaded it.
  const loaded = useRef<ModelInfo | null>(null);
  useEffect(
    () => () => {
      const model = loaded.current;
      const source = model ? engineSource(model) : null;
      if (source) void callEngine('inference.unload', { source }).catch(() => undefined);
    },
    [],
  );

  const run = async () => {
    if (!info || !text.trim() || running) return;
    loaded.current = info;
    setRunning(true);
    try {
      const trace = await runTrace(info, text);
      setResult({ trace, error: null, missingPackages: [] });
      setPosition(null);
    } catch (error) {
      setResult({
        trace: null,
        error: errorMessage(error),
        missingPackages: missingPackagesOf(error),
      });
    } finally {
      setRunning(false);
    }
  };

  const trace = result.trace;
  // Without a choice, look at the last token, where the next prediction is made.
  const current = trace
    ? Math.min(position ?? trace.tokens.length - 1, trace.tokens.length - 1)
    : null;

  const head =
    trace && selected?.kind === 'head' && selected.layer !== null && selected.index !== null
      ? { layer: selected.layer, index: selected.index }
      : null;
  const headKey = trace && head ? `${trace.id}:${head.layer}:${head.index}` : null;
  useEffect(() => {
    if (!trace || !head || !headKey) return;
    let cancelled = false;
    loadAttention(trace, head.layer, head.index).then(
      (values) => {
        if (!cancelled) setAttention({ key: headKey, values });
      },
      () => {
        if (!cancelled) setAttention(null);
      },
    );
    return () => {
      cancelled = true;
    };
    // The key covers the trace and the head.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [headKey]);

  const view = useMemo((): InferenceView | null => {
    if (!trace || current === null) return null;
    return {
      metric,
      headLevels: headLevels(trace, metric),
      layerLevels: layerLevels(trace, current),
      notes: lensNotes(lensAt(trace, current), visibleText),
    };
  }, [trace, current, metric]);

  return {
    text,
    setText,
    running,
    run,
    trace,
    error: result.error,
    missingPackages: result.missingPackages,
    position: current,
    setPosition,
    metric,
    setMetric,
    head,
    attention: attention && attention.key === headKey ? attention.values : null,
    view,
  };
}

export type InferenceState = ReturnType<typeof useInference>;
