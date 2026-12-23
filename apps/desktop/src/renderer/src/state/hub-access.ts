import { create } from 'zustand';

/**
 * Counts how often the Hugging Face token changed. With another token the Hub shows other
 * repositories, so what it answered before no longer counts.
 */
export const useHubAccess = create<{ changes: number }>()(() => ({ changes: 0 }));

export function hubAccessChanged(): void {
  useHubAccess.setState(({ changes }) => ({ changes: changes + 1 }));
}
