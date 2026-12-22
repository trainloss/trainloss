import { create } from 'zustand';
import type { DirEntry } from '@shared/ipc';
import { invoke, subscribe } from '../lib/bridge';
import { movedPath } from '../lib/paths';
import { useWorkspace } from './workspace';

export interface TreeRow {
  entry: DirEntry;
  depth: number;
  expanded: boolean;
}

interface TreeState {
  /** Listings of directories that have been loaded, keyed by path. */
  children: Record<string, DirEntry[]>;
  expanded: Record<string, true>;
  selected: string | null;
  load(dir: string): Promise<void>;
  toggle(dir: string): void;
  expand(dir: string): Promise<void>;
  select(path: string | null): void;
  /** Keeps a renamed folder open, and the selection on what was renamed. */
  rename(from: string, to: string): void;
  reset(): void;
}

export const useTree = create<TreeState>()((set, get) => ({
  children: {},
  expanded: {},
  selected: null,

  async load(dir) {
    try {
      const entries = await invoke('fs:list', dir);
      set((state) => ({ children: { ...state.children, [dir]: entries } }));
    } catch {
      // The folder was removed or is unreadable; drop it from the tree.
      set((state) => {
        const children = { ...state.children };
        delete children[dir];
        const expanded = { ...state.expanded };
        delete expanded[dir];
        return { children, expanded };
      });
    }
  },

  toggle(dir) {
    if (get().expanded[dir]) {
      set((state) => {
        const expanded = { ...state.expanded };
        delete expanded[dir];
        return { expanded };
      });
    } else {
      void get().expand(dir);
    }
  },

  async expand(dir) {
    set((state) => ({ expanded: { ...state.expanded, [dir]: true } }));
    if (!get().children[dir]) await get().load(dir);
  },

  select: (path) => set({ selected: path }),

  rename(from, to) {
    const move = <T>(entries: Record<string, T>) =>
      Object.fromEntries(
        Object.entries(entries).map(([path, value]) => [movedPath(path, from, to), value]),
      );
    set((state) => ({
      // The listings hold full paths, so the ones that moved are read again.
      children: Object.fromEntries(
        Object.entries(state.children).filter(([path]) => movedPath(path, from, to) === path),
      ),
      expanded: move(state.expanded),
      selected: state.selected && movedPath(state.selected, from, to),
    }));
    for (const dir of Object.keys(get().expanded)) {
      if (!get().children[dir]) void get().load(dir);
    }
  },

  reset: () => set({ children: {}, expanded: {}, selected: null }),
}));

/** Flattens the visible part of the tree into rows for rendering. */
export function visibleRows(
  root: string,
  children: Record<string, DirEntry[]>,
  expanded: Record<string, true>,
): TreeRow[] {
  const rows: TreeRow[] = [];
  const walk = (dir: string, depth: number) => {
    for (const entry of children[dir] ?? []) {
      const isOpen = entry.kind === 'directory' && expanded[entry.path] === true;
      rows.push({ entry, depth, expanded: isOpen });
      if (isOpen) walk(entry.path, depth + 1);
    }
  };
  walk(root, 0);
  return rows;
}

export function initTree(): void {
  useWorkspace.subscribe((state, previous) => {
    if (state.workspace?.root === previous.workspace?.root) return;
    useTree.getState().reset();
    if (state.workspace) void useTree.getState().load(state.workspace.root);
  });

  subscribe('fs:changed', ({ paths }) => {
    const { children, load } = useTree.getState();
    for (const path of paths) {
      if (children[path]) void load(path);
    }
  });

  const root = useWorkspace.getState().workspace?.root;
  if (root) void useTree.getState().load(root);
}
