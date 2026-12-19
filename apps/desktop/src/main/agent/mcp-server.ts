import { randomBytes, timingSafeEqual } from 'node:crypto';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import { invalidInput } from './input';
import type { Tool } from './types';

/**
 * TrainLoss's own tools as an MCP server, for Claude Code and Codex, which bring their own
 * file and command tools but cannot otherwise reach the app. It speaks the Streamable HTTP
 * transport with plain JSON answers and no server-sent events, on 127.0.0.1 only. Each turn
 * opens a session with its own bearer token, valid until the turn ends; requests from web
 * pages (which carry an Origin header) and for any other host name are refused.
 */

/** Protocol versions this server can speak, newest first. */
export const PROTOCOL_VERSIONS = ['2025-11-25', '2025-06-18', '2025-03-26'] as const;
const MAX_BODY = 4 * 1024 * 1024;

type Json = Record<string, unknown>;

function isObject(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export interface SessionOptions {
  /**
   * Asks the user before a tool that changes something runs. Null when the client asks
   * the user itself, as Claude Code does through TrainLoss's permission prompts.
   */
  approve: ((tool: Tool, input: Json) => Promise<boolean>) | null;
  signal: AbortSignal;
}

export interface ToolSession {
  url: string;
  token: string;
  close(): void;
}

interface RpcError {
  code: number;
  message: string;
}

export class ToolServer {
  private server: Server | null = null;
  private starting: Promise<void> | null = null;
  private port = 0;
  private readonly sessions = new Map<string, SessionOptions>();

  constructor(
    private readonly tools: () => Tool[],
    private readonly info: { name: string; title: string; version: string; instructions: string },
  ) {}

  /** Starts a session for one turn. Its token stops working when it is closed. */
  async open(options: SessionOptions): Promise<ToolSession> {
    await this.listen();
    const token = randomBytes(32).toString('base64url');
    this.sessions.set(token, options);
    return {
      url: `http://127.0.0.1:${this.port}/mcp`,
      token,
      close: () => {
        this.sessions.delete(token);
      },
    };
  }

  async close(): Promise<void> {
    this.sessions.clear();
    const server = this.server;
    this.server = null;
    this.starting = null;
    if (server) await new Promise<void>((done) => server.close(() => done()));
  }

  private listen(): Promise<void> {
    this.starting ??= new Promise((resolve, reject) => {
      const server = createServer((request, response) => {
        this.handle(request, response).catch(() => {
          if (!response.headersSent) response.writeHead(500);
          response.end();
        });
      });
      server.on('error', reject);
      server.listen(0, '127.0.0.1', () => {
        this.port = (server.address() as AddressInfo).port;
        this.server = server;
        // The app quits whether or not a client is still connected.
        server.unref();
        resolve();
      });
    });
    return this.starting;
  }

  private session(request: IncomingMessage): SessionOptions | null {
    const header = request.headers.authorization ?? '';
    const match = /^Bearer (\S+)$/.exec(header);
    if (!match) return null;
    const given = Buffer.from(match[1]!);
    for (const [token, options] of this.sessions) {
      const known = Buffer.from(token);
      if (known.length === given.length && timingSafeEqual(known, given)) return options;
    }
    return null;
  }

  private async handle(request: IncomingMessage, response: ServerResponse): Promise<void> {
    const host = request.headers.host ?? '';
    if (
      request.headers.origin !== undefined ||
      (host !== `127.0.0.1:${this.port}` && host !== `localhost:${this.port}`)
    ) {
      response.writeHead(403).end();
      return;
    }
    if ((request.url ?? '').split('?')[0] !== '/mcp') {
      response.writeHead(404).end();
      return;
    }
    // A missing or ended session is refused without a 401, which clients answer by
    // starting an OAuth sign-in that this server does not offer.
    const session = this.session(request);
    if (!session) {
      response.writeHead(403, { 'Content-Type': 'text/plain' }).end('This session has ended');
      return;
    }
    if (request.method === 'DELETE') {
      response.writeHead(200).end();
      return;
    }
    if (request.method !== 'POST') {
      // No stream of server messages: everything is answered in the POST response.
      response.writeHead(405, { Allow: 'POST, DELETE' }).end();
      return;
    }

    let body: unknown;
    try {
      body = JSON.parse(await readBody(request));
    } catch {
      send(response, 400, rpcError(null, { code: -32700, message: 'Parse error' }));
      return;
    }
    const messages = Array.isArray(body) ? body : [body];
    const answers: Json[] = [];
    for (const message of messages) {
      // Notifications and responses need no answer.
      if (!isObject(message) || typeof message['method'] !== 'string' || !('id' in message)) {
        continue;
      }
      answers.push(await this.request(message, session));
    }
    if (!answers.length) {
      response.writeHead(202).end();
      return;
    }
    send(response, 200, Array.isArray(body) ? answers : answers[0]!);
  }

  private async request(message: Json, session: SessionOptions): Promise<Json> {
    const id = message['id'] as string | number | null;
    const params = isObject(message['params']) ? message['params'] : {};
    switch (message['method']) {
      case 'initialize': {
        const asked = params['protocolVersion'];
        const version = PROTOCOL_VERSIONS.includes(asked as (typeof PROTOCOL_VERSIONS)[number])
          ? asked
          : PROTOCOL_VERSIONS[0];
        return rpcResult(id, {
          protocolVersion: version,
          capabilities: { tools: { listChanged: false } },
          serverInfo: { name: this.info.name, title: this.info.title, version: this.info.version },
          instructions: this.info.instructions,
        });
      }
      case 'ping':
        return rpcResult(id, {});
      case 'tools/list':
        return rpcResult(id, {
          tools: this.tools().map((tool) => ({
            name: tool.name,
            description: tool.description,
            inputSchema: tool.schema,
            annotations: {
              readOnlyHint: !tool.needsApproval,
              destructiveHint: tool.needsApproval,
              openWorldHint: false,
            },
          })),
        });
      case 'tools/call':
        return rpcResult(id, await this.call(params, session));
      default:
        return rpcError(id, {
          code: -32601,
          message: `Method not found: ${String(message['method'])}`,
        });
    }
  }

  private async call(params: Json, session: SessionOptions): Promise<Json> {
    const text = (value: string, isError: boolean): Json => ({
      content: [{ type: 'text', text: value }],
      isError,
    });
    const tool = this.tools().find((candidate) => candidate.name === params['name']);
    if (!tool) return text(`There is no tool named ${String(params['name'])}`, true);
    const input = isObject(params['arguments']) ? params['arguments'] : {};
    const problem = invalidInput(tool, input);
    if (problem) return text(`Invalid input: ${problem}`, true);
    if (session.signal.aborted)
      return text('The user stopped the agent before this call ran.', true);
    if (tool.needsApproval && session.approve && !(await session.approve(tool, input))) {
      return text('The user denied this call.', true);
    }
    try {
      return text(await tool.run(input, session.signal), false);
    } catch (error) {
      return text((error as Error).message, true);
    }
  }
}

function rpcResult(id: unknown, result: Json): Json {
  return { jsonrpc: '2.0', id, result };
}

function rpcError(id: unknown, error: RpcError): Json {
  return { jsonrpc: '2.0', id, error };
}

function send(response: ServerResponse, status: number, body: unknown): void {
  response.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
}

function readBody(request: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks: Buffer[] = [];
    request.on('data', (chunk: Buffer) => {
      size += chunk.length;
      if (size > MAX_BODY) {
        reject(new Error('Request too large'));
        request.destroy();
        return;
      }
      chunks.push(chunk);
    });
    request.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    request.on('error', reject);
  });
}
