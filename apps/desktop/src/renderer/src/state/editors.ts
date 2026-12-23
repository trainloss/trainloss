import { networkLandmarkFor } from '@trainloss/models';
import { create } from 'zustand';
import { cacheFolderRepo, notebookModelSource, parseNotebookModelSource } from '@shared/models';
import { runName } from '@shared/runs';
import { basename, isWithin, movedPath } from '../lib/paths';
import { documentedDataset } from '../views/dataset/composition';
import { customModelFor } from './custom-models';
import { keepTabs, moveTabMemory } from './tab-memory';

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
  | { kind: 'paper'; key: string; title: string }
  /** Models, datasets and papers on this computer and the Hugging Face Hub. */
  | { kind: 'search' };

export interface EditorTab {
  id: string;
  input: EditorInput;
  title: string;
  dirty: boolean;
  /** The file is gone from disk, deleted or moved by another program. */
  missing?: boolean;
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
    case 'search':
      return 'search';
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
    case 'search':
      return 'Search';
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

/** The file or folder a tab reads from; null for what comes from elsewhere. */
function readsFrom(input: EditorInput): string | null {
  switch (input.kind) {
    case 'file':
      return input.path;
    case 'model':
      return parseNotebookModelSource(input.source)?.path ?? input.source;
    case 'dataset':
    case 'run':
      return input.source;
    default:
      return null;
  }
}

/** Whether a tab still works once the open folder changes from `from` to `to`. */
function outlives(input: EditorInput, from: string, to: string | null): boolean {
  // Git answers for the repository the open folder is in.
  if (input.kind === 'diff' || input.kind === 'commit') {
    return to !== null && isWithin(input.root, to);
  }
  const path = readsFrom(input);
  return path === null || !isWithin(from, path) || (to !== null && isWithin(to, path));
}

/** The tabs in `kept`, with the last one active when the active one is not among them. */
function keeping(kept: EditorTab[], activeId: string | null) {
  const stays = kept.some((tab) => tab.id === activeId);
  return { tabs: kept, activeId: stays ? activeId : (kept[kept.length - 1]?.id ?? null) };
}

interface EditorsState {
  tabs: EditorTab[];
  activeId: string | null;
  open(input: EditorInput): void;
  activate(id: string): void;
  /** Shows something else in a tab's place. A tab that shows it already takes over instead. */
  replace(id: string, input: EditorInput): void;
  close(id: string): void;
  closeOthers(id: string): void;
  /** Closes the tabs that belong to a folder no longer open. */
  leaveFolder(from: string, to: string | null): void;
  /** Closes what was open from a deleted file or folder, except unsaved work. */
  closeDeleted(path: string): void;
  setMissing(id: string, missing: boolean): void;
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

  replace(id, input) {
    const { tabs, activeId } = get();
    const next = editorId(input);
    if (next === id || !tabs.some((tab) => tab.id === id)) return;
    const tab: EditorTab = { id: next, input, title: editorTitle(input), dirty: false };
    set({
      tabs: tabs.some((entry) => entry.id === next)
        ? tabs.filter((entry) => entry.id !== id)
        : tabs.map((entry) => (entry.id === id ? tab : entry)),
      activeId: activeId === id ? next : activeId,
    });
  },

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
    set((state) =>
      keeping(
        state.tabs.filter((tab) => outlives(tab.input, from, to)),
        state.activeId,
      ),
    );
  },

  closeDeleted(path) {
    set((state) =>
      keeping(
        state.tabs.filter((tab) => {
          const source = readsFrom(tab.input);
          return tab.dirty || source === null || !isWithin(path, source);
        }),
        state.activeId,
      ),
    );
  },

  setMissing(id, missing) {
    const tab = get().tabs.find((candidate) => candidate.id === id);
    if (!tab || Boolean(tab.missing) === missing) return;
    set((state) => ({
      tabs: state.tabs.map((entry) => (entry.id === id ? { ...entry, missing } : entry)),
    }));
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
        moveTabMemory(tab.id, id);
        return { ...tab, input, id, title: editorTitle(input) };
      });
      return { tabs, activeId };
    });
  },
}));

useEditors.subscribe(({ tabs }, previous) => {
  if (tabs !== previous.tabs) keepTabs(tabs.map((tab) => tab.id));
});
