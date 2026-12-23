import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { Download } from '@shared/hub';

const bridge = vi.hoisted(() => ({ invoke: vi.fn() }));
vi.mock('../lib/bridge', () => ({
  invoke: bridge.invoke,
  subscribe: () => () => undefined,
  errorMessage: String,
}));

const { bringModel, newlyEnded, progressOf, timeLeft, useDownloads } = await import('./downloads');

function download(id: string, changes: Partial<Download> = {}): Download {
  return {
    id,
    kind: 'model',
    repository: 'owner/name',
    title: 'owner/name',
    state: 'running',
    bytes: 1000,
    received: 250,
    rate: 10,
    error: null,
    path: null,
    ...changes,
  };
}

describe('newlyEnded', () => {
  it('reports each end once, and none that ended before the window opened', () => {
    const before = [download('a'), download('b', { state: 'waiting' }), download('c')];
    const now = [
      download('a', { state: 'done' }),
      download('b', { state: 'failed' }),
      download('c'),
      download('d', { state: 'failed' }),
    ];
    expect(newlyEnded(before, now).map(({ id }) => id)).toEqual(['a', 'b']);
    expect(newlyEnded(now, now)).toEqual([]);
  });
});

describe('progress', () => {
  it('says how far a download is and how long it takes', () => {
    expect(progressOf(download('a'))).toBe(0.25);
    expect(progressOf(download('a', { bytes: 0 }))).toBe(0);
    expect(timeLeft(download('a'))).toBe('1 min left');
    expect(timeLeft(download('a', { rate: 100 }))).toBe('8 s left');
    expect(timeLeft(download('a', { bytes: 1e6, rate: 100 }))).toBe('2 h 47 min left');
    expect(timeLeft(download('a', { rate: 0 }))).toBeNull();
  });
});

describe('bringModel', () => {
  const report = (...items: Download[]) => useDownloads.setState({ items });
  const bring = (signal?: AbortSignal) => {
    const outcome = bringModel('owner/name', signal).then(
      () => 'here',
      (error: Error) => error.message,
    );
    return vi.waitFor(() => expect(bridge.invoke).toHaveBeenCalled()).then(() => ({ outcome }));
  };

  beforeEach(() => {
    bridge.invoke.mockReset().mockResolvedValue(download('m', { state: 'waiting' }));
    report();
  });

  it('waits until the model is here', async () => {
    const { outcome } = await bring();
    expect(bridge.invoke).toHaveBeenCalledWith('hub:downloadModel', 'owner/name');
    report(download('m'));
    report(download('m', { state: 'done' }));
    expect(await outcome).toBe('here');
  });

  it('does not take an earlier failure for its own', async () => {
    report(download('m', { state: 'failed', error: 'No connection' }));
    const { outcome } = await bring();
    await vi.waitFor(() => expect(useDownloads.getState().items[0]?.state).toBe('waiting'));
    report(download('m', { state: 'failed', error: 'The disk is full' }));
    expect(await outcome).toBe('The disk is full');
  });

  it('ends when the download is cancelled, or nothing waits for it any more', async () => {
    const { outcome } = await bring();
    report(download('m'));
    report();
    expect(await outcome).toBe('The download of owner/name was cancelled');

    const view = new AbortController();
    const closed = await bring(view.signal);
    report(download('m'));
    view.abort(new Error('closed'));
    expect(await closed.outcome).toBe('closed');
  });
});
