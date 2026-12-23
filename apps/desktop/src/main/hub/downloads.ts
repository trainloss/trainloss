import { mkdir, statfs } from 'node:fs/promises';
import { dirname } from 'node:path';
import { formatBytes } from '@shared/format';
import type { Download } from '@shared/hub';
import type { HubClient } from './client';
import { arrivingPath, fileSize, transferAll, type RemoteFile } from './transfer';

/** A download worked out: what to fetch, and what to do once it is all there. */
export interface Plan {
  /** The folder the files go to, for checking the free space. */
  folder: string;
  files: RemoteFile[];
  /** Puts everything in its final place, and gives the path to open. */
  finish(): Promise<string>;
}

/** What a download was asked for: enough to start it again after a restart. */
export type DownloadRequest =
  | { kind: 'model'; repository: string }
  | {
      kind: 'dataset';
      repository: string;
      subset: string;
      splits: { name: string; files: number | null }[];
      folder: string;
      /** The highest folder made for it, which goes again if the download is cancelled. */
      made: string | null;
    };

export interface DownloadKey {
  id: string;
  title: string;
  request: DownloadRequest;
}

export interface DownloadsOptions {
  client: HubClient;
  plan(request: DownloadRequest): Promise<Plan>;
  /** Removes what an unfinished download left behind. */
  discard(request: DownloadRequest): Promise<void>;
  /** The unfinished downloads, kept so they are still listed after a restart. */
  load(): Promise<DownloadKey[]>;
  save(unfinished: DownloadKey[]): Promise<void>;
  onChange(downloads: Download[]): void;
}

interface Entry extends DownloadKey {
  view: Download;
  stop: AbortController | null;
  /** Bytes that came over the network, and how many there were at recent moments. */
  arrived: number;
  samples: [at: number, arrived: number][];
}

/** Downloads that run at the same time. The others wait their turn. */
const RUNNING = 2;
const REPORT_MS = 250;
const RATE_WINDOW_MS = 5000;
/** Left free on the disk, which other programs and the system need to keep working. */
const SPARE_BYTES = 200 * 1024 * 1024;

/** Free space on the disk a folder is on, or null when it cannot be told. */
async function freeSpace(folder: string): Promise<number | null> {
  for (let path = folder; ; path = dirname(path)) {
    try {
      const { bavail, bsize } = await statfs(path);
      return bavail * bsize;
    } catch {
      // The folder may not be made yet, but one above it is there.
      if (dirname(path) === path) return null;
    }
  }
}

async function checkSpace(plan: Plan): Promise<void> {
  let needed = 0;
  for (const { target, size } of plan.files) {
    const there = (await fileSize(target)) ?? (await fileSize(arrivingPath(target))) ?? 0;
    needed += Math.max(0, size - there);
  }
  if (!needed) return;
  const free = await freeSpace(plan.folder);
  if (free !== null && free < needed + SPARE_BYTES) {
    throw new Error(
      `This needs ${formatBytes(needed)} of space, and the disk has ${formatBytes(free)} free`,
    );
  }
}

/**
 * The app's downloads, in the order they were asked for. One that fails or is cut short
 * keeps what has arrived and goes on from there; one that is cancelled leaves nothing.
 */
export class Downloads {
  private readonly entries = new Map<string, Entry>();
  /** The work going on for a download, cleaning up after a cancelled one included. */
  private readonly busy = new Map<string, Promise<void>>();
  private readonly watchers = new Set<() => void>();
  private report: NodeJS.Timeout | null = null;

  constructor(private readonly options: DownloadsOptions) {}

  list(): Download[] {
    return [...this.entries.values()].map(({ view }) => ({ ...view }));
  }

  /** What the unfinished downloads were asked for. */
  requests(): DownloadRequest[] {
    return [...this.entries.values()]
      .filter(({ view }) => view.state !== 'done')
      .map(({ request }) => request);
  }

  /** Lists the downloads that were not finished when the app last closed. */
  async restore(): Promise<void> {
    for (const key of await this.options.load()) {
      if (this.entries.has(key.id)) continue;
      const { view } = this.add(key, 'failed');
      view.error = 'Stopped when TrainLoss closed';
    }
    this.changed();
  }

  /** Starts a download, or goes on with one that failed. */
  start(key: DownloadKey): Download {
    const known = this.entries.get(key.id);
    if (known?.view.state === 'waiting' || known?.view.state === 'running') {
      return { ...known.view };
    }
    const entry = this.add(key, 'waiting');
    this.keep();
    this.changed();
    this.next();
    return { ...entry.view };
  }

  retry(id: string): void {
    const entry = this.entries.get(id);
    if (entry?.view.state === 'failed') this.start(entry);
  }

  /** Stops a download and removes what arrived. A finished one only leaves the list. */
  cancel(id: string): void {
    const entry = this.entries.get(id);
    if (!entry) return;
    this.entries.delete(id);
    this.keep();
    this.changed();
    // A running one cleans up itself, once nothing writes to its files any more.
    if (entry.stop) entry.stop.abort();
    else if (entry.view.state !== 'done') this.work(id, () => this.options.discard(entry.request));
  }

  /** Waits until a download ends or `ms` have passed. Null when it was cancelled. */
  wait(id: string, ms: number, signal?: AbortSignal): Promise<Download | null> {
    return new Promise((resolve) => {
      const end = () => {
        clearTimeout(timer);
        this.watchers.delete(check);
        signal?.removeEventListener('abort', end);
        const view = this.entries.get(id)?.view;
        resolve(view ? { ...view } : null);
      };
      const check = () => {
        const state = this.entries.get(id)?.view.state;
        if (state !== 'waiting' && state !== 'running') end();
      };
      const timer = setTimeout(end, ms);
      signal?.addEventListener('abort', end, { once: true });
      this.watchers.add(check);
      check();
    });
  }

  private add({ id, title, request }: DownloadKey, state: Download['state']): Entry {
    const { kind, repository } = request;
    const entry: Entry = {
      id,
      title,
      request,
      view: {
        id,
        kind,
        repository,
        title,
        state,
        bytes: 0,
        received: 0,
        rate: 0,
        error: null,
        path: null,
      },
      stop: null,
      arrived: 0,
      samples: [],
    };
    this.entries.set(id, entry);
    return entry;
  }

  /** Runs work for a download after whatever is still going on for it. */
  private work(id: string, task: () => Promise<void>): void {
    const before = this.busy.get(id) ?? Promise.resolve();
    const done = before
      .then(task)
      .catch(() => undefined)
      .finally(() => {
        if (this.busy.get(id) === done) this.busy.delete(id);
      });
    this.busy.set(id, done);
  }

  private next(): void {
    const all = [...this.entries.values()];
    let free = RUNNING - all.filter(({ view }) => view.state === 'running').length;
    for (const entry of all) {
      if (free <= 0) break;
      if (entry.view.state !== 'waiting') continue;
      free -= 1;
      entry.stop = new AbortController();
      entry.view.state = 'running';
      this.work(entry.id, () => this.run(entry, entry.stop!.signal).finally(() => this.next()));
    }
    this.changed();
  }

  private async run(entry: Entry, signal: AbortSignal): Promise<void> {
    const { view, request } = entry;
    try {
      signal.throwIfAborted();
      const plan = await this.options.plan(request);
      signal.throwIfAborted();
      view.bytes = plan.files.reduce((sum, file) => sum + file.size, 0);
      await checkSpace(plan);
      await mkdir(plan.folder, { recursive: true });
      await transferAll(this.options.client, plan.files, {
        signal,
        onBytes: (change, fresh) => {
          view.received += change;
          if (fresh) entry.arrived += change;
          this.progressed();
        },
      });
      view.path = await plan.finish();
      view.state = 'done';
    } catch (error) {
      if (signal.aborted) {
        await this.options.discard(request);
        return;
      }
      view.state = 'failed';
      view.error = error instanceof Error ? error.message : String(error);
    } finally {
      entry.stop = null;
      view.rate = 0;
    }
    this.keep();
    this.changed();
  }

  private keep(): void {
    const unfinished = [...this.entries.values()]
      .filter(({ view }) => view.state !== 'done')
      .map(({ id, title, request }) => ({ id, title, request }));
    void this.options.save(unfinished).catch(() => undefined);
  }

  /** Reports soon, with whatever else arrives until then. */
  private progressed(): void {
    this.report ??= setTimeout(() => this.changed(), REPORT_MS);
  }

  private changed(): void {
    if (this.report) clearTimeout(this.report);
    this.report = null;
    const at = Date.now();
    for (const { view, arrived, samples } of this.entries.values()) {
      if (view.state !== 'running') continue;
      samples.push([at, arrived]);
      while (samples.length > 2 && at - samples[0]![0] > RATE_WINDOW_MS) samples.shift();
      const [since, before] = samples[0]!;
      if (at - since >= REPORT_MS) view.rate = ((arrived - before) / (at - since)) * 1000;
    }
    this.options.onChange(this.list());
    for (const check of [...this.watchers]) check();
  }
}
