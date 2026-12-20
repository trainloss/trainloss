import { visibleText } from '@trainloss/viz';
import { headLevels, layerLevels, lensAt, lensNotes, type InferenceTrace } from '../inference';
import type { InferenceView } from '../useInference';

export type Step =
  { kind: 'tokens' } | { kind: 'embed' } | { kind: 'layer'; layer: number } | { kind: 'output' };

/**
 * Where a step is in the model, for the 3D view: -2 for the tokens, -1 for the
 * embeddings, then each layer, then the output at the layer count.
 */
export function stepProgress(step: Step | undefined, layers: number): number | null {
  if (!step) return null;
  switch (step.kind) {
    case 'tokens':
      return -2;
    case 'embed':
      return -1;
    case 'layer':
      return step.layer;
    case 'output':
      return layers;
  }
}

/**
 * What the 3D view draws for the pass so far: the step it is at, head and layer levels up
 * to there, and what the model would predict after each layer it has passed.
 */
export function passView(trace: InferenceTrace | null, step: Step | undefined) {
  const progress = trace ? stepProgress(step, trace.layerCount) : null;
  if (!trace || progress === null) return { progress: null, view: null };
  const position = trace.tokens.length - 1;
  const heads = new Map([...headLevels(trace, 'spread')].filter(([layer]) => layer <= progress));
  const levels = layerLevels(trace, position).map((value, layer) =>
    layer <= progress ? value : 0,
  );
  // The predictions up to the output of the layer the pass is at.
  const reach = progress + 1;
  const notes =
    lensNotes(lensAt(trace, position), visibleText)
      ?.filter((note) => note.from <= reach)
      .map((note) => ({ ...note, to: Math.min(note.to, reach) })) ?? null;
  const view: InferenceView = {
    metric: 'spread',
    headLevels: heads,
    layerLevels: levels,
    notes,
  };
  return { progress, view };
}
