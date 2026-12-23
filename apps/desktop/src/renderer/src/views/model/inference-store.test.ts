import { beforeEach, describe, expect, it, vi } from 'vitest';
import { TRACE_GONE } from '@shared/engine';
import type { Download } from '@shared/hub';
import type { ModelInfo } from '@shared/models';
import type * as Engine from '../../state/engine';

const bridge = vi.hoisted(() => ({ invoke: vi.fn() }));
vi.mock('../../lib/bridge', () => ({
  invoke: bridge.invoke,
  subscribe: vi.fn(),
  errorMessage: (error: unknown) => String(error),
}));
const engine = vi.hoisted(() => ({ callEngine: vi.fn() }));
vi.mock('../../state/engine', async (importOriginal) => ({
  ...(await importOriginal<typeof Engine>()),
  callEngine: engine.callEngine,
}));

const { useDownloads } = await import('../../state/downloads');
const { EngineError } = await import('../../state/engine');
const { runTrace, traceDetail } = await import('./inference');

const floats = (values: number[]) =>
  btoa(String.fromCharCode(...new Uint8Array(new Float32Array(values).buffer)));

const RAW = {
  id: 41,
  device: 'cpu',
  dtype: 'float32',
  tokens: [{ id: 5, text: 'the' }],
  truncated: false,
  layerCount: 1,
  headCount: 1,
  residualNorms: floats([1, 2]),
  updateNorms: floats([1]),
  heads: { spread: floats([0.5]), previous: floats([0.1]), first: floats([0.2]) },
  lens: null,
  next: null,
  texts: { '5': 'the' },
  elapsedMs: 3600,
};

const INFO: ModelInfo = {
  source: 'hf:org/model',
  name: 'model',
  path: null,
  config: null,
  tensors: [],
  files: [],
  hasTokenizer: true,
  revision: 'abc123',
  cached: '/cache/models--org--model/snapshots/abc123',
};

describe('running a text', () => {
  beforeEach(() => {
    bridge.invoke.mockReset();
    engine.callEngine.mockReset();
    useDownloads.setState({ items: [] });
  });

  it('downloads a model that is not on this computer first', async () => {
    const download = { id: 'model:org/model', state: 'running', error: null } as Download;
    bridge.invoke.mockImplementation(async (channel: string) =>
      channel === 'hub:downloadModel' ? download : null,
    );
    engine.callEngine.mockResolvedValue(RAW);
    const run = runTrace({ ...INFO, cached: null }, 'the');
    await vi.waitFor(() => expect(useDownloads.getState().items).toHaveLength(1));
    expect(bridge.invoke).toHaveBeenCalledWith('hub:downloadModel', 'org/model');
    expect(engine.callEngine).not.toHaveBeenCalled();
    useDownloads.setState({ items: [{ ...download, state: 'done' }] });
    expect((await run).id).toBe(41);
  });

  it('does not download one whose text ran before, or another revision', async () => {
    bridge.invoke.mockImplementation(async (channel: string) =>
      channel === 'passCache:get' ? JSON.stringify(RAW) : null,
    );
    expect((await runTrace({ ...INFO, cached: null }, 'the')).cached).toBe(true);
    bridge.invoke.mockResolvedValue(null);
    engine.callEngine.mockResolvedValue(RAW);
    await runTrace({ ...INFO, cached: null, source: 'hf:org/model@v2' }, 'the');
    expect(bridge.invoke.mock.calls.some(([channel]) => channel === 'hub:downloadModel')).toBe(
      false,
    );
  });

  it('reads a text run before from the store, without the engine', async () => {
    bridge.invoke.mockImplementation(async (channel: string) =>
      channel === 'passCache:get' ? JSON.stringify(RAW) : undefined,
    );
    const trace = await runTrace(INFO, 'the');
    expect(trace.cached).toBe(true);
    expect(trace.id).toBe(41);
    expect(engine.callEngine).not.toHaveBeenCalled();
    const [, key] = bridge.invoke.mock.calls[0] as [string, { key: string; files: null }];
    expect(JSON.parse(key.key)).toMatchObject({
      source: { kind: 'hub', repo: 'org/model', revision: 'abc123' },
      text: 'the',
    });
  });

  it('runs a new text in the engine and stores it', async () => {
    bridge.invoke.mockImplementation(async (channel: string) =>
      channel === 'passCache:get' ? null : undefined,
    );
    engine.callEngine.mockResolvedValue(RAW);
    const trace = await runTrace(INFO, 'the cat');
    expect(trace.cached).toBe(false);
    expect(engine.callEngine).toHaveBeenCalledWith('inference.trace', {
      source: { kind: 'hub', repo: 'org/model', revision: 'abc123' },
      text: 'the cat',
    });
    expect(bridge.invoke).toHaveBeenCalledWith(
      'passCache:put',
      expect.objectContaining({ files: null }),
      JSON.stringify(RAW),
    );
  });

  it('runs a stored trace again under its id before reading its details', async () => {
    bridge.invoke.mockImplementation(async (channel: string) =>
      channel === 'passCache:get' ? null : undefined,
    );
    engine.callEngine.mockResolvedValueOnce(RAW);
    const trace = await runTrace(INFO, 'the dog');
    engine.callEngine
      .mockRejectedValueOnce(new EngineError('The trace is out of date.', TRACE_GONE))
      .mockResolvedValueOnce(RAW)
      .mockResolvedValueOnce({ values: 'AAAA' });
    const detail = await traceDetail(trace, 'inference.output', {});
    expect(detail).toEqual({ values: 'AAAA' });
    expect(engine.callEngine).toHaveBeenNthCalledWith(3, 'inference.trace', {
      source: { kind: 'hub', repo: 'org/model', revision: 'abc123' },
      text: 'the dog',
      id: 41,
    });
    expect(bridge.invoke).toHaveBeenCalledWith(
      'passCache:put',
      expect.anything(),
      JSON.stringify({ values: 'AAAA' }),
    );
  });
});
