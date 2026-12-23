import type { HubFailure } from '@shared/hub';
import { hubProblem } from './problem';

/** A request to the Hub that failed, with a message for the user. */
export class HubError extends Error {
  constructor(
    message: string,
    /** The answer's status, or null when there was no answer. */
    readonly status: number | null,
    readonly code: string | null = null,
    options?: ErrorOptions,
  ) {
    super(message, options);
  }

  /** True when the Hub could not be reached at all, as without a connection. */
  get unreachable(): boolean {
    return this.status === null;
  }

  /** True when the repository is there, and its author gives access to its files. */
  get locked(): boolean {
    return this.code === 'GatedRepo';
  }
}

/** A failed request in the form the window gets it. */
export function hubFailure(error: unknown): HubFailure {
  const message = error instanceof Error ? error.message : String(error);
  if (!(error instanceof HubError)) return { kind: 'other', message };
  if (error.unreachable) return { kind: 'offline', message };
  const status = error.status ?? 0;
  // A repository that needs access, or one that is private or not there: the Hub does not
  // say which, and a token is what may help.
  if (error.locked || status === 401 || status === 403) return { kind: 'locked', message };
  if (status === 404) return { kind: 'missing', message };
  return { kind: status === 429 || status >= 500 ? 'busy' : 'other', message };
}

export type Fetcher = (url: string, init: RequestInit) => Promise<Response>;

export interface HubClientOptions {
  fetch: Fetcher;
  /** The user's Hugging Face token, or null without one. */
  token(): Promise<string | null>;
  /** The Hub's address. A mirror or a private Hub sets another with HF_ENDPOINT. */
  endpoint?: string | undefined;
  now?: () => number;
}

const HUB = 'https://huggingface.co';
const ANSWER_TIMEOUT_MS = 30_000;
/** How long an answer is used again, so going back to a page asks for nothing. */
const FRESH_MS = 5 * 60_000;
const MAX_KEPT = 200;
/** Larger answers, such as the file list of a huge dataset, are not kept in memory. */
const MAX_KEPT_CHARACTERS = 1_000_000;

export interface HubAnswerBody {
  text: string;
  /** Where the next page of a list starts, from the Link header. */
  next: string | null;
}

/** The cursor of the next page in a Link header, or null on the last page. */
export function nextCursor(link: string | null): string | null {
  const address = /<([^>]+)>\s*;\s*rel="next"/.exec(link ?? '')?.[1];
  if (!address) return null;
  try {
    return new URL(address).searchParams.get('cursor');
  } catch {
    return null;
  }
}

/**
 * Requests to the Hugging Face Hub and its dataset server. The token goes to the Hub's own
 * addresses only: a file's address sends the reader on to a storage server, which gets no
 * token.
 */
export class HubClient {
  readonly endpoint: string;
  /** The service that counts, previews and searches the rows of datasets. */
  readonly rowsEndpoint: string;
  private readonly kept = new Map<string, { at: number; body: HubAnswerBody }>();
  private readonly asking = new Map<string, Promise<HubAnswerBody>>();
  private readonly now: () => number;

  constructor(private readonly options: HubClientOptions) {
    this.endpoint = (options.endpoint?.trim() || HUB).replace(/\/+$/, '');
    // The same rule the Hugging Face libraries use.
    this.rowsEndpoint = this.endpoint.replace(/^https:\/\//, 'https://datasets-server.');
    this.now = options.now ?? Date.now;
  }

  get host(): string {
    return new URL(this.endpoint).host;
  }

  /** Whether an address is the Hub's own, so it may be sent the token. */
  owns(url: string): boolean {
    const { origin } = new URL(url);
    return origin === new URL(this.endpoint).origin || origin === new URL(this.rowsEndpoint).origin;
  }

  async hasToken(): Promise<boolean> {
    return Boolean(await this.options.token());
  }

  /** A request whose answer is the caller's to read. Fails when it is not a success. */
  async open(address: string, init: RequestInit = {}): Promise<Response> {
    const url = address.startsWith('/') ? `${this.endpoint}${address}` : address;
    const token = this.owns(url) ? await this.options.token() : null;
    const headers = new Headers(init.headers);
    if (token) headers.set('Authorization', `Bearer ${token}`);

    // The time limit is for the answer to start. Reading a large file takes as long as it takes.
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), ANSWER_TIMEOUT_MS);
    const signal = init.signal
      ? AbortSignal.any([init.signal, controller.signal])
      : controller.signal;
    let response: Response;
    try {
      response = await this.options.fetch(url, { ...init, headers, signal });
    } catch (error) {
      if (init.signal?.aborted) throw error;
      const { host } = new URL(url);
      const message = controller.signal.aborted
        ? `${host} did not answer in ${ANSWER_TIMEOUT_MS / 1000} seconds`
        : `Could not reach ${host}. Check the internet connection`;
      throw new HubError(message, null, null, { cause: error });
    } finally {
      clearTimeout(timer);
    }
    const code = response.headers.get('X-Error-Code');
    const answer = { code, limit: response.headers.get('RateLimit') };
    const problem = hubProblem(response.status, answer, Boolean(token));
    if (problem) {
      await response.body?.cancel().catch(() => undefined);
      throw new HubError(problem, response.status, code);
    }
    return response;
  }

  /** A text answer, from memory when the same was asked a moment ago. */
  async read(address: string): Promise<HubAnswerBody> {
    const known = this.kept.get(address);
    if (known && this.now() - known.at < FRESH_MS) {
      // Asked for again, so it is the last one to go.
      this.kept.delete(address);
      this.kept.set(address, known);
      return known.body;
    }
    let asking = this.asking.get(address);
    if (!asking) {
      asking = this.ask(address).finally(() => this.asking.delete(address));
      this.asking.set(address, asking);
    }
    return asking;
  }

  private async ask(address: string): Promise<HubAnswerBody> {
    const response = await this.open(address);
    const body = { text: await response.text(), next: nextCursor(response.headers.get('Link')) };
    this.kept.delete(address);
    if (body.text.length <= MAX_KEPT_CHARACTERS) {
      this.kept.set(address, { at: this.now(), body });
      for (const oldest of this.kept.keys()) {
        if (this.kept.size <= MAX_KEPT) break;
        this.kept.delete(oldest);
      }
    }
    return body;
  }

  async json<T>(address: string): Promise<T> {
    return JSON.parse((await this.read(address)).text) as T;
  }

  /** Forgets every kept answer, as when the token changes and other repositories open. */
  forget(): void {
    this.kept.clear();
  }
}
