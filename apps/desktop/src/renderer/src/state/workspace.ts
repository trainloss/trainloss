import { create } from 'zustand';
import type { WorkspaceInfo } from '@shared/ipc';
import { invoke, subscribe } from '../lib/bridge';
import { useEditors } from './editors';

interface WorkspaceState {
  workspace: WorkspaceInfo | null;
  recent: string[];
  ready: boolean;
  open(path?: string): Promise<void>;
  close(): Promise<void>;
}

export const useWorkspace = create<WorkspaceState>()(() => ({
  workspace: null,
  recent: [],
  ready: false,
  async open(path) {
    await invoke('workspace:open', path);
  },
  async close() {
    await invoke('workspace:close');
  },
}));

async function refreshRecent() {
  useWorkspace.setState({ recent: await invoke('workspace:recent') });
}

export async function initWorkspace(): Promise<void> {
  subscribe('workspace:changed', (workspace) => {
    // The main process asked about unsaved files before it changed folders.
    const left = useWorkspace.getState().workspace?.root;
    const root = workspace?.root ?? null;
    if (left && left !== root) useEditors.getState().leaveFolder(left, root);
    useWorkspace.setState({ workspace });
    void refreshRecent();
  });
  const [workspace, recent] = await Promise.all([
    invoke('workspace:current'),
    invoke('workspace:recent'),
  ]);
  useWorkspace.setState({ workspace, recent, ready: true });
}
