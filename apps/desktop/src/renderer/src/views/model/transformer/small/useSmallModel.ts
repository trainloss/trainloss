import type { ArchitectureSpec } from '@trainloss/models';
import { useEffect, useState } from 'react';
import { lessonKey, type SmallText } from './lesson';
import type { SmallRequest, SmallResponse } from './protocol';
import type { Trained } from './train';

/** Small models trained this session, newest last, so going back to a text is instant. */
const trainedModels = new Map<string, Trained>();
const KEEP = 16;

function remember(key: string, trained: Trained): void {
  trainedModels.delete(key);
  trainedModels.set(key, trained);
  while (trainedModels.size > KEEP) trainedModels.delete(trainedModels.keys().next().value!);
}

/**
 * The small model for a model's design and a text, trained in a worker the first time and
 * kept afterwards. Null until it is ready.
 */
export function useSmallModel(
  spec: ArchitectureSpec | null,
  text: SmallText | null,
): { trained: Trained | null; busy: boolean; error: string | null } {
  const key = spec && text ? lessonKey(JSON.stringify(spec), text) : null;
  const [, setDone] = useState<string | null>(null);
  const [failure, setFailure] = useState<{ key: string; message: string } | null>(null);

  useEffect(() => {
    if (!key || !spec || !text || trainedModels.has(key)) return;
    const worker = new Worker(new URL('./small.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (event: MessageEvent<SmallResponse>) => {
      const answer = event.data;
      if ('trained' in answer) {
        remember(answer.key, answer.trained);
        setDone(answer.key);
      } else {
        setFailure({ key: answer.key, message: answer.error });
      }
      worker.terminate();
    };
    worker.onerror = (event) => {
      setFailure({ key, message: event.message || 'The numbers could not be worked out' });
      worker.terminate();
    };
    const request: SmallRequest = {
      key,
      spec,
      vocab: text.vocab.length,
      tokens: text.ids.length,
      lesson: text.lesson,
    };
    worker.postMessage(request);
    return () => worker.terminate();
    // The key stands for the spec and the text.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const trained = key ? (trainedModels.get(key) ?? null) : null;
  const error = failure && failure.key === key ? failure.message : null;
  return { trained, busy: Boolean(key && !trained && !error), error };
}
