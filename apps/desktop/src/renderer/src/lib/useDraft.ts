import { useCallback, useState } from 'react';

/**
 * A local copy of a value that the reader edits, such as a field's text. It follows the
 * value while untouched and starts over from it whenever the value itself changes.
 */
export function useDraft<T>(value: T) {
  const [state, setState] = useState<{ base: T; draft: T } | null>(null);
  const draft = state && Object.is(state.base, value) ? state.draft : value;
  const set = useCallback(
    (next: T | ((previous: T) => T)) =>
      setState((previous) => {
        const current = previous && Object.is(previous.base, value) ? previous.draft : value;
        return {
          base: value,
          draft: typeof next === 'function' ? (next as (previous: T) => T)(current) : next,
        };
      }),
    [value],
  );
  return [draft, set] as const;
}
