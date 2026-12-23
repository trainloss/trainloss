import { create } from 'zustand';
import type { LocalDataset, LocalModel } from '@shared/hub';
import { invoke } from '../lib/bridge';
import { notifyError } from './notifications';
import { useWorkspace } from './workspace';

/** The models and datasets on this computer, for the side bar and the Search page. */
export const useLibrary = create<{
  models: LocalModel[];
  datasets: LocalDataset[];
  loaded: boolean;
}>()(() => ({ models: [], datasets: [], loaded: false }));

let reading: Promise<void> | null = null;
let stale = false;

/** Reads the library again. A call while it is being read has it read once more after. */
export function refreshLibrary(): Promise<void> {
  if (reading) {
    stale = true;
    return reading;
  }
  reading = Promise.all([invoke('models:library'), invoke('datasets:library')])
    .then(([models, datasets]) => useLibrary.setState({ models, datasets, loaded: true }))
    .catch(notifyError)
    .finally(() => {
      reading = null;
      if (!stale) return;
      stale = false;
      void refreshLibrary();
    });
  return reading;
}

let following = false;

/** Reads the library, and again whenever another folder opens. */
export function followLibrary(): void {
  if (following) return;
  following = true;
  void refreshLibrary();
  useWorkspace.subscribe(({ workspace }, before) => {
    if (workspace?.root !== before.workspace?.root) void refreshLibrary();
  });
}
