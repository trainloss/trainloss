import { create } from 'zustand';

/** Details about the active editor shown in the status bar. */
interface StatusState {
  cursor: { line: number; column: number; selected: number } | null;
  language: string | null;
}

export const useStatus = create<StatusState>()(() => ({
  cursor: null,
  language: null,
}));
