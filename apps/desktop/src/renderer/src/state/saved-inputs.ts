import type { Stroke } from '@trainloss/models';
import { create } from 'zustand';
import { persist } from 'zustand/middleware';

/** What a saved input holds, by the kind of editor that made it. */
export type SavedValue =
  | { kind: 'strokes'; strokes: Stroke[] }
  | { kind: 'grid'; size: number; cells: number[] }
  | { kind: 'image'; size: number; data: string }
  | { kind: 'text'; text: string; target?: string };

export interface SavedInput {
  id: string;
  name: string;
  /** Inputs are offered to models that read the same kind: digit, photocells, image… */
  family: string;
  value: SavedValue;
  savedAt: number;
}

interface SavedInputsState {
  items: SavedInput[];
  save(family: string, name: string, value: SavedValue): SavedInput;
  remove(id: string): void;
}

export const useSavedInputs = create<SavedInputsState>()(
  persist(
    (set) => ({
      items: [],
      save(family, name, value) {
        const item: SavedInput = {
          id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`,
          name,
          family,
          value,
          savedAt: Date.now(),
        };
        set((state) => ({ items: [...state.items, item] }));
        return item;
      },
      remove: (id) => set((state) => ({ items: state.items.filter((item) => item.id !== id) })),
    }),
    { name: 'trainloss.saved-inputs', version: 1 },
  ),
);
