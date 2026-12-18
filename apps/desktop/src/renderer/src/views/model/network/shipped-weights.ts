import { readSafetensors, safetensorsMetadata } from '@trainloss/models';
import { useEffect, useState } from 'react';
import lenet1989 from '../../../assets/weights/lenet-1989.safetensors?url';
import lenet5 from '../../../assets/weights/lenet-5.safetensors?url';
import perceptron from '../../../assets/weights/mark-i-perceptron.safetensors?url';

/** Weights trained by TrainLoss and shipped with the app, by file name. */
const FILES: Record<string, string> = {
  'lenet-5.safetensors': lenet5,
  'lenet-1989.safetensors': lenet1989,
  'mark-i-perceptron.safetensors': perceptron,
};

export interface ShippedWeights {
  tensors: Map<string, Float32Array>;
  /** Each tensor's shape as trained, to fit it to a layer an edit resized. */
  shapes: Map<string, number[]>;
  /** How they were trained, in a sentence. */
  note: string;
  /** The file as shipped, for saving next to a notebook. */
  bytes: Uint8Array;
}

/** How shipped weights were trained, from the file's header. */
interface TrainingDetails {
  /** Written out in full, for weights not trained on a digit set. */
  note?: string;
  dataset: string;
  trainImages: number;
  testImages: number;
  epochs: number;
  testAccuracy: number;
}

const cache = new Map<string, Promise<ShippedWeights>>();

function load(file: string): Promise<ShippedWeights> {
  const url = FILES[file];
  if (!url) return Promise.reject(new Error(`No weights named ${file}`));
  let pending = cache.get(file);
  if (!pending) {
    pending = fetch(url)
      .then((response) => {
        if (!response.ok) throw new Error(`Could not read ${file}`);
        return response.arrayBuffer();
      })
      .then((buffer) => {
        const read = [...readSafetensors(buffer)];
        const tensors = new Map(read.map(([key, value]) => [key, value.values]));
        const shapes = new Map(read.map(([key, value]) => [key, value.shape.slice()]));
        const raw = safetensorsMetadata(buffer)?.['trainloss'];
        const details = raw ? (JSON.parse(raw) as TrainingDetails) : null;
        const note = details?.note
          ? details.note
          : details
            ? `Trained by TrainLoss on the ${details.trainImages.toLocaleString('en-US')} ${details.dataset} training digits for ${details.epochs} epochs. It reads ${(details.testAccuracy * 100).toFixed(1)}% of the ${details.testImages.toLocaleString('en-US')} test digits correctly.`
            : 'Trained by TrainLoss.';
        return { tensors, shapes, note, bytes: new Uint8Array(buffer) };
      });
    cache.set(file, pending);
    pending.catch(() => cache.delete(file));
  }
  return pending;
}

/** The shipped weights for a demo, once loaded, or null while loading or when there are none. */
export function useShippedWeights(file: string | null): ShippedWeights | null {
  const [loaded, setLoaded] = useState<{ file: string; weights: ShippedWeights } | null>(null);
  useEffect(() => {
    if (!file) return;
    let cancelled = false;
    load(file).then(
      (weights) => {
        if (!cancelled) setLoaded({ file, weights });
      },
      (error: unknown) => console.error(error),
    );
    return () => {
      cancelled = true;
    };
  }, [file]);
  return file && loaded?.file === file ? loaded.weights : null;
}
