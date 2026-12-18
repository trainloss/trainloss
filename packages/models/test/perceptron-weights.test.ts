import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  analyzeNetwork,
  NETWORK_LANDMARKS,
  networkParameters,
  readSafetensors,
  safetensorsMetadata,
  trainPerceptron,
} from '../src';
import { safetensorsBytes } from '../src/codegen/files';

// The Mark I Perceptron's response layer, trained ahead of time with the perceptron rule
// and shipped with the app. The rule only adds and takes away whole association
// outputs, so the weights come out the same on every machine.
const FILE = join(
  __dirname,
  '../../../apps/desktop/src/renderer/src/assets/weights/mark-i-perceptron.safetensors',
);

function trainedFile(): Uint8Array {
  const spec = NETWORK_LANDMARKS.find((entry) => entry.id === 'mark-i-perceptron')!.network;
  const shapes = new Map(
    networkParameters(spec, analyzeNetwork(spec)).map((tensor) => [tensor.key, tensor.shape]),
  );
  const result = trainPerceptron(spec);
  const tensors = new Map(
    [...result.trained].map(([key, values]) => [key, { shape: shapes.get(key)!, values }]),
  );
  return safetensorsBytes(tensors, {
    trainloss: JSON.stringify({
      note: result.note,
      examples: result.examples,
      epochs: result.epochs,
      tested: result.tested,
      testAccuracy: result.accuracy,
    }),
  });
}

describe('shipped perceptron weights', () => {
  it('are what the perceptron rule gives', () => {
    const bytes = trainedFile();
    // WRITE_WEIGHTS=1 writes the file after a change to the training.
    if (process.env.WRITE_WEIGHTS || !existsSync(FILE)) writeFileSync(FILE, bytes);
    expect(Buffer.from(readFileSync(FILE)).equals(Buffer.from(bytes))).toBe(true);
  });

  it('say how they were trained', () => {
    const buffer = readFileSync(FILE);
    const array = buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
    const details = JSON.parse(safetensorsMetadata(array)!['trainloss']!) as {
      note: string;
      testAccuracy: number;
    };
    expect(details.note).toMatch(/^Trained by TrainLoss with the perceptron rule/);
    expect(details.testAccuracy).toBeGreaterThan(0.5);
    expect([...readSafetensors(array).keys()].length).toBeGreaterThan(0);
  });
});
