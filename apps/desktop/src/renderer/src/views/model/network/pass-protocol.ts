import type { Ablations, NetworkSpec, PassInput, PassStep } from '@trainloss/models';

/** A pass for the worker to run. */
export interface PassRequest {
  id: number;
  spec: NetworkSpec;
  input: PassInput;
  ablations: Ablations;
  /** Trained values by state-dict key; everything else is untrained. */
  trained: [string, Float32Array][];
  /** Train the response layer with the perceptron rule before the pass. */
  perceptron: boolean;
}

export type PassMessage =
  | { id: number; kind: 'trained'; tensors: [string, Float32Array][]; note: string }
  | {
      id: number;
      kind: 'step';
      step: Omit<PassStep, 'input'>;
      /** The step read the previous step's output; false for steps that start the data. */
      readsPrevious: boolean;
      index: number;
      total: number;
    }
  | { id: number; kind: 'done'; elapsedMs: number }
  | { id: number; kind: 'error'; message: string };
