/// <reference lib="webworker" />
import {
  analyzeNetwork,
  networkParameters,
  NetworkWeights,
  runNetwork,
  trainPerceptron,
} from '@trainloss/models';
import type { PassMessage, PassRequest } from './pass-protocol';

/**
 * Runs passes off the main thread, so a large network does not freeze the window. Each
 * step is posted as soon as it is done; the next one starts from it.
 */

let perceptron: { key: string; tensors: [string, Float32Array][]; note: string } | null = null;

const scope = self as unknown as DedicatedWorkerGlobalScope;

scope.onmessage = (event: MessageEvent<PassRequest>) => {
  const request = event.data;
  const post = (message: PassMessage) => scope.postMessage(message);
  const started = performance.now();
  try {
    const analysis = analyzeNetwork(request.spec);
    const trained = new Map(request.trained);
    let note: string | null = null;
    if (request.perceptron) {
      const key = JSON.stringify(request.spec);
      if (perceptron?.key !== key) {
        const result = trainPerceptron(request.spec);
        perceptron = { key, tensors: [...result.trained], note: result.note };
      }
      for (const [name, values] of perceptron.tensors) trained.set(name, values);
      note = perceptron.note;
      post({ id: request.id, kind: 'trained', tensors: perceptron.tensors, note });
    }
    const weights = new NetworkWeights(networkParameters(request.spec, analysis), trained);
    runNetwork(
      request.spec,
      weights,
      request.input,
      {
        ablations: request.ablations,
        onStep(step, index, total) {
          // The input is the previous step's output; the page already has it.
          const { input, ...rest } = step;
          post({
            id: request.id,
            kind: 'step',
            step: rest,
            readsPrevious: input !== null,
            index,
            total,
          });
        },
      },
      analysis,
    );
    post({ id: request.id, kind: 'done', elapsedMs: Math.round(performance.now() - started) });
  } catch (error) {
    post({
      id: request.id,
      kind: 'error',
      message: error instanceof Error ? error.message : String(error),
    });
  }
};
