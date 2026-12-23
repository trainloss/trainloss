import { useCallback, useEffect, useState } from 'react';
import type { HubFailure, HubResult } from '@shared/hub';
import { errorMessage } from '../../lib/bridge';
import { useHubAccess } from '../../state/hub-access';

/** Answers shown before, so going back to something shows it at once. */
const kept = new Map<string, unknown>();
const MAX_KEPT = 80;
/** Moving through the results with the arrow keys asks only for the one it rests on. */
const REST_MS = 120;

export interface HubAnswer<T> {
  value: T | null;
  failure: HubFailure | null;
  /** True until there is either of them. A value can be null too: a repository has no card. */
  loading: boolean;
  retry(): void;
}

function keep(key: string, value: unknown): void {
  kept.delete(key);
  kept.set(key, value);
  for (const oldest of kept.keys()) {
    if (kept.size <= MAX_KEPT) break;
    kept.delete(oldest);
  }
}

/**
 * Asks the Hub for something called `name`; null asks for nothing. The answer stays for as
 * long as the name does.
 */
export function useHub<T>(name: string | null, ask: () => Promise<HubResult<T>>): HubAnswer<T> {
  const changes = useHubAccess((state) => state.changes);
  const key = name === null ? null : `${changes} ${name}`;
  const [answer, setAnswer] = useState<{
    key: string;
    value: T | null;
    failure: HubFailure | null;
  } | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (key === null || kept.has(key)) return;
    let cancelled = false;
    const timer = setTimeout(() => {
      ask()
        .catch((error: unknown): HubResult<T> => ({
          ok: false,
          failure: { kind: 'other', message: errorMessage(error) },
        }))
        .then((result) => {
          if (result.ok) keep(key, result.value);
          if (cancelled) return;
          setAnswer(
            result.ok
              ? { key, value: result.value, failure: null }
              : { key, value: null, failure: result.failure },
          );
        });
    }, REST_MS);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
    // The key says everything `ask` depends on.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, attempt]);

  const retry = useCallback(() => {
    setAnswer(null);
    setAttempt((value) => value + 1);
  }, []);

  if (key !== null && kept.has(key)) {
    return { value: kept.get(key) as T, failure: null, loading: false, retry };
  }
  const current = answer?.key === key ? answer : null;
  return {
    value: current?.value ?? null,
    failure: current?.failure ?? null,
    loading: key !== null && current === null,
    retry,
  };
}
