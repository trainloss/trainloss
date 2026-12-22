import type { Ablations, ModelConfig, NetworkSpec } from '@trainloss/models';
import { create } from 'zustand';
import { persist } from 'zustand/middleware';

/** Ablations of a transformer checkpoint, by layer index from 0. */
export interface TransformerAblations {
  skip: number[];
  heads: Record<string, number[]>;
}

/** Changes made to one model in the Edit view. */
export interface ModelEdits {
  /** The edited layers of a network, or undefined for the published design. */
  spec?: NetworkSpec;
  /** The edited configuration of a transformer, or undefined for the checkpoint's own. */
  config?: ModelConfig;
  ablations?: Ablations;
  transformerAblations?: TransformerAblations;
}

interface ModelEditsState {
  bySource: Record<string, ModelEdits>;
  update(source: string, patch: Partial<ModelEdits>): void;
  reset(source: string): void;
  /** Files edits under new sources, as when the file a model is read from is renamed. */
  move(newSource: (source: string) => string): void;
}

/** Edits survive closing the model and restarting the app, until the reader resets them. */
export const useModelEdits = create<ModelEditsState>()(
  persist(
    (set) => ({
      bySource: {},
      update: (source, patch) =>
        set((state) => ({
          bySource: { ...state.bySource, [source]: { ...state.bySource[source], ...patch } },
        })),
      reset: (source) =>
        set((state) => {
          const next = { ...state.bySource };
          delete next[source];
          return { bySource: next };
        }),
      move: (newSource) =>
        set((state) => ({
          bySource: Object.fromEntries(
            Object.entries(state.bySource).map(([source, edits]) => [newSource(source), edits]),
          ),
        })),
    }),
    { name: 'trainloss.model-edits', version: 1 },
  ),
);

export const NO_TRANSFORMER_ABLATIONS: TransformerAblations = { skip: [], heads: {} };
