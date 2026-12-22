import { networkLandmarkFor } from '@trainloss/models';
import { create } from 'zustand';
import { cacheFolderRepo } from '@shared/models';
import { runName } from '@shared/runs';
import { documentedDataset } from '../views/dataset/composition';
import { customModelFor } from './custom-models';

/** Everything that can be open in an editor tab. */
export type EditorInput =
  | { kind: 'file'; path: string }
  | { kind: 'model'; source: string }
  | { kind: 'dataset'; source: string }
  | { kind: 'run'; source: string }
  /** One file's uncommitted changes: staged, or not yet staged. `root` is the repository's. */
  | { kind: 'diff'; root: string; path: string; staged: boolean; from?: string }
  | { kind: 'commit'; root: string; sha: string }
  /** A paper, by the key `paperKey` gives it, read in the PDF viewer. */
  | { kind: 'paper'; key: string; title: string };

export interface EditorTab {
  id: string;
  input: EditorInput;
  title: string;
  dirty: boolean;
}

export function editorId(input: EditorInput): string {
  switch (input.kind) {
    case 'file':
      return `file:${input.path}`;
    case 'diff':
      return `diff:${input.staged ? 'staged' : 'changes'}:${input.root}:${input.path}`;
    case 'commit':
      return `commit:${input.root}:${input.sha}`;
    case 'paper':
      return `paper:${input.key}`;
    default:
      return `${input.kind}:${input.source}`;
  }
}

function basename(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

export function editorTitle(input: EditorInput): string {
  switch (input.kind) {
    case 'file':
      return basename(input.path);
    case 'model': {
      // Models from notebooks are named by their class: notebook:<path>#<class>.
      if (input.source.startsWith('notebook:'))
        return input.source.slice(input.source.lastIndexOf('#') + 1);
      return (
        networkLandmarkFor(input.source)?.name ??
        customModelFor(input.source)?.name ??
        cacheFolderRepo(basename(input.source)) ??
        basename(input.source)
      );
    }
    case 'dataset':
      return documentedDataset(input.source)?.name ?? basename(input.source);
    case 'run':
      return runName(input.source);
    case 'diff':
      return `${basename(input.path.replace(/\/$/, ''))} (${input.staged ? 'staged' : 'changes'})`;
    case 'commit':
      return `Commit ${input.sha.slice(0, 7)}`;
    case 'paper':
      return input.title;
  }
}

interface EditorsState {
  tabs: EditorTab[];
  activeId: string | null;
  open(input: EditorInput): void;
  activate(id: string): void;
  close(id: string): void;
  closeOthers(id: string): void;
  setDirty(id: string, dirty: boolean): void;
  rename(oldPath: string, newPath: string): void;
}

export const useEditors = create<EditorsState>()((set, get) => ({
  tabs: [],
  activeId: null,

  open(input) {
    const id = editorId(input);
    if (!get().tabs.some((tab) => tab.id === id)) {
      const tab: EditorTab = { id, input, title: editorTitle(input), dirty: false };
      set((state) => ({ tabs: [...state.tabs, tab] }));
    }
    set({ activeId: id });
  },

  activate: (id) => set({ activeId: id }),

  close(id) {
    const { tabs, activeId } = get();
    const index = tabs.findIndex((tab) => tab.id === id);
    if (index === -1) return;
    const next = tabs.filter((tab) => tab.id !== id);
    let nextActive = activeId;
    if (activeId === id) {
      const neighbour = next[Math.min(index, next.length - 1)];
      nextActive = neighbour ? neighbour.id : null;
    }
    set({ tabs: next, activeId: nextActive });
  },

  closeOthers(id) {
    set((state) => ({ tabs: state.tabs.filter((tab) => tab.id === id), activeId: id }));
  },

  setDirty(id, dirty) {
    set((state) => ({
      tabs: state.tabs.map((tab) =>
        tab.id === id && tab.dirty !== dirty ? { ...tab, dirty } : tab,
      ),
    }));
  },

  rename(oldPath, newPath) {
    set((state) => {
      const tabs = state.tabs.map((tab) => {
        if (tab.input.kind !== 'file' || tab.input.path !== oldPath) return tab;
        const input: EditorInput = { kind: 'file', path: newPath };
        return { ...tab, input, id: editorId(input), title: editorTitle(input) };
      });
      const activeId = state.activeId === `file:${oldPath}` ? `file:${newPath}` : state.activeId;
      return { tabs, activeId };
    });
  },
}));
