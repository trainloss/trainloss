/**
 * A JSON-RPC 2.0 client over line-delimited streams. It knows nothing about processes,
 * which keeps it easy to test.
 */

import {
  isInstallablePackage,
  type EngineCallResult,
  type InstallablePackage,
} from '@shared/engine';

export class RpcError extends Error {
  constructor(
    message: string,
    readonly code: number,
    readonly data?: unknown,
  ) {
    super(message);
  }
}

interface Pending {
  resolve(value: unknown): void;
  reject(error: Error): void;
  timer: NodeJS.Timeout | null;
}

export class RpcClient {
  private nextId = 1;
  private readonly pending = new Map<number, Pending>();
  private buffer = '';

  constructor(
    private readonly write: (line: string) => void,
    private readonly onNotification: (method: string, params: unknown) => void,
  ) {}

  call<T>(method: string, params: Record<string, unknown> = {}, timeoutMs = 0): Promise<T> {
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      const timer =
        timeoutMs > 0
          ? setTimeout(() => {
              this.pending.delete(id);
              reject(new RpcError(`${method} timed out`, -32000));
            }, timeoutMs)
          : null;
      this.pending.set(id, { resolve: resolve as (value: unknown) => void, reject, timer });
      this.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
    });
  }

  /** Feeds raw output from the server; complete lines are parsed. */
  receive(chunk: string): void {
    this.buffer += chunk;
    let newline = this.buffer.indexOf('\n');
    while (newline !== -1) {
      const line = this.buffer.slice(0, newline).trim();
      this.buffer = this.buffer.slice(newline + 1);
      if (line) this.handle(line);
      newline = this.buffer.indexOf('\n');
    }
  }

  private handle(line: string): void {
    let message: {
      id?: number | null;
      method?: string;
      params?: unknown;
      result?: unknown;
      error?: { code: number; message: string; data?: unknown };
    };
    try {
      message = JSON.parse(line);
    } catch {
      return;
    }
    if (message.method && message.id === undefined) {
      this.onNotification(message.method, message.params);
      return;
    }
    if (typeof message.id !== 'number') return;
    const pending = this.pending.get(message.id);
    if (!pending) return;
    this.pending.delete(message.id);
    if (pending.timer) clearTimeout(pending.timer);
    if (message.error) {
      pending.reject(new RpcError(message.error.message, message.error.code, message.error.data));
    } else pending.resolve(message.result);
  }

  /** Rejects every call still waiting, for example when the server exits. */
  failAll(reason: string): void {
    for (const [id, pending] of this.pending) {
      if (pending.timer) clearTimeout(pending.timer);
      pending.reject(new RpcError(reason, -32000));
      this.pending.delete(id);
    }
    this.buffer = '';
  }

  get busy(): boolean {
    return this.pending.size > 0;
  }
}

/** The result the renderer receives for a call that threw. */
export function failedCall(error: unknown): EngineCallResult & { ok: false } {
  if (!(error instanceof RpcError)) {
    return { ok: false, code: -32000, message: (error as Error).message };
  }
  // Offer an install only when the app may install every package named.
  const missing = (error.data as { packages?: unknown } | undefined)?.packages;
  const installable =
    Array.isArray(missing) &&
    missing.length > 0 &&
    missing.every((name) => typeof name === 'string' && isInstallablePackage(name));
  return {
    ok: false,
    code: error.code,
    message: error.message,
    ...(installable ? { missingPackages: missing as InstallablePackage[] } : {}),
  };
}
