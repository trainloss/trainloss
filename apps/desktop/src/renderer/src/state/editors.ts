import { networkLandmarkFor } from '@trainloss/models';
import { create } from 'zustand';
import { cacheFolderRepo, notebookModelSource, parseNotebookModelSource } from '@shared/models';
import { runName } from '@shared/runs';
import { basename, isWithin, movedPath } from '../lib/paths';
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

export function editorTitle(input: EditorInput): string {
  switch (input.kind) {
    case 'file':
      return basename(input.path);
    case 'model': {
      const code = parseNotebookModelSource(input.source);
      if (code) return code.className;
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

/** A model's source once a file or folder it is read from was renamed. */
export function movedModelSource(source: string, from: string, to: string): string {
  const code = parseNotebookModelSource(source);
  return code
    ? notebookModelSource(movedPath(code.path, from, to), code.className)
    : movedPath(source, from, to);
}

/** What a tab shows once `from`, a file or a folder, was renamed to `to`. */
function movedInput(input: EditorInput, from: string, to: string): EditorInput {
  switch (input.kind) {
    case 'file':
      return { ...input, path: movedPath(input.path, from, to) };
    case 'model':
      return { ...input, source: movedModelSource(input.source, from, to) };
    case 'dataset':
    case 'run':
      return { ...input, source: movedPath(input.source, from, to) };
    default:
      return input;
  }
}

/** Whether a tab still works once the open folder changes from `from` to `to`. */
function outlives(input: EditorInput, from: string, to: string | null): boolean {
  const stays = (path: string) => !isWithin(from, path) || (to !== null && isWithin(to, path));
  switch (input.kind) {
    case 'file':
      return stays(input.path);
    case 'model':
      return stays(parseNotebookModelSource(input.source)?.path ?? input.source);
    case 'dataset':
    case 'run':
      return stays(input.source);
    case 'diff':
    case 'commit':
      // Git answers for the repository the open folder is in.
      return to !== null && isWithin(input.root, to);
    case 'paper':
      return true;
  }
}

interface EditorsState {
  tabs: EditorTab[];
  activeId: string | null;
  open(input: EditorInput): void;
  activate(id: string): void;
  close(id: string): void;
  closeOthers(id: string): void;
  /** Closes the tabs that belong to a folder no longer open. */
  leaveFolder(from: string, to: string | null): void;
  setDirty(id: string, dirty: boolean): void;
  /** Follows a renamed file or folder in every tab that shows something from it. */
  rename(from: string, to: string): void;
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

  leaveFolder(from, to) {
    set((state) => {
      const tabs = state.tabs.filter((tab) => outlives(tab.input, from, to));
      const kept = tabs.some((tab) => tab.id === state.activeId);
      return { tabs, activeId: kept ? state.activeId : (tabs[tabs.length - 1]?.id ?? null) };
    });
  },

  setDirty(id, dirty) {
    // Whoever follows the tabs hears only of real changes. A notebook on its way to a new
    // path has no tab there yet, and must not look closed.
    const tab = get().tabs.find((candidate) => candidate.id === id);
    if (!tab || tab.dirty === dirty) return;
    set((state) => ({
      tabs: state.tabs.map((entry) => (entry.id === id ? { ...entry, dirty } : entry)),
    }));
  },

  rename(from, to) {
    set((state) => {
      let { activeId } = state;
      const tabs = state.tabs.map((tab) => {
        const input = movedInput(tab.input, from, to);
        const id = editorId(input);
        if (id === tab.id) return tab;
        if (activeId === tab.id) activeId = id;
        return { ...tab, input, id, title: editorTitle(input) };
      });
      return { tabs, activeId };
    });
  },
}));
