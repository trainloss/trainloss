import { create } from 'zustand';
import type { Download } from '@shared/hub';
import { hubSource } from '@shared/models';
import { invoke, subscribe } from '../lib/bridge';
import { useEditors } from './editors';
import { refreshLibrary } from './library';
import { notify, notifyError } from './notifications';

/** Downloads from the Hugging Face Hub, which the main process runs. */
export const useDownloads = create<{ items: Download[] }>()(() => ({ items: [] }));

/** Opens what a finished download brought. */
export function openDownload(download: Download): void {
  if (download.kind === 'model') {
    useEditors.getState().open({ kind: 'model', source: hubSource(download.repository) });
  } else if (download.path) {
    useEditors.getState().open({ kind: 'dataset', source: download.path });
  }
}

/** Whether a download is still going on. */
export const isActive = ({ state }: Download): boolean =>
  state === 'waiting' || state === 'running';

/** The downloads that ended since the last report. */
export function newlyEnded(before: readonly Download[], now: readonly Download[]): Download[] {
  const running = new Set(before.filter(isActive).map(({ id }) => id));
  return now.filter(({ id, state }) => running.has(id) && (state === 'done' || state === 'failed'));
}

/** Downloads a model for something that needs it on this computer, and waits for it. */
export async function bringModel(repository: string, signal?: AbortSignal): Promise<void> {
  const started = await invoke('hub:downloadModel', repository);
  const find = () => useDownloads.getState().items.find(({ id }) => id === started.id);
  // The list may still have one that failed before, which this one takes the place of.
  if (isActive(started) && !(find() && isActive(find()!))) {
    useDownloads.setState(({ items }) => ({
      items: [...items.filter(({ id }) => id !== started.id), started],
    }));
  }
  await new Promise<void>((resolve, reject) => {
    const check = () => {
      const download = find();
      if (download && isActive(download) && !signal?.aborted) return;
      unsubscribe();
      signal?.removeEventListener('abort', check);
      if (download?.state === 'done') resolve();
      else if (signal?.aborted) reject(signal.reason as Error);
      else reject(new Error(download?.error ?? `The download of ${repository} was cancelled`));
    };
    const unsubscribe = useDownloads.subscribe(check);
    signal?.addEventListener('abort', check);
    check();
  });
}

export function initDownloads(): void {
  subscribe('hub:downloads', (items) => {
    const ended = newlyEnded(useDownloads.getState().items, items);
    useDownloads.setState({ items });
    for (const download of ended) {
      if (download.state === 'done') {
        notify(`Downloaded ${download.title}`, 'info', {
          label: 'Open',
          run: () => openDownload(download),
        });
      } else {
        notify(`Could not download ${download.title}. ${download.error ?? ''}`.trim(), 'error', {
          label: 'Try again',
          run: () => void invoke('hub:retry', download.id).catch(notifyError),
        });
      }
    }
    if (ended.some(({ state }) => state === 'done')) void refreshLibrary();
  });
  invoke('hub:downloads')
    .then((items) => useDownloads.setState({ items }))
    .catch(notifyError);
}

/** How far a download is, from 0 to 1. */
export function progressOf({ bytes, received }: Pick<Download, 'bytes' | 'received'>): number {
  return bytes ? Math.min(1, received / bytes) : 0;
}

/** The time a download still needs, in words, or null while nothing arrives. */
export function timeLeft({ bytes, received, rate }: Download): string | null {
  if (rate <= 0 || !bytes) return null;
  const seconds = (bytes - received) / rate;
  if (seconds < 60) return `${Math.max(1, Math.round(seconds))} s left`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min left`;
  const hours = Math.floor(seconds / 3600);
  return `${hours} h ${Math.round((seconds % 3600) / 60)} min left`;
}
