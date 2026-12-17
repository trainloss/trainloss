import { create } from 'zustand';
import { invoke, subscribe } from '../lib/bridge';

const MAX_LINES = 2000;

interface OutputState {
  lines: string[];
  clear(): void;
}

export const useOutput = create<OutputState>()((set) => ({
  lines: [],
  clear: () => set({ lines: [] }),
}));

export async function initOutput(): Promise<void> {
  subscribe('output:append', ({ lines }) =>
    useOutput.setState((state) => ({ lines: [...state.lines, ...lines].slice(-MAX_LINES) })),
  );
  const history = await invoke('output:history');
  useOutput.setState((state) => ({ lines: [...history, ...state.lines].slice(-MAX_LINES) }));
}
