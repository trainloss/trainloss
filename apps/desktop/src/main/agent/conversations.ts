import { createHash, randomUUID } from 'node:crypto';
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { AgentItem, ContextSize, ConversationSummary } from '@shared/agent';
import type { Turn } from './types';

/**
 * Conversations with the agent, kept per project in the app's data folder, never in the
 * project itself. A project has one live conversation at a time; earlier ones stay to be
 * read and reopened.
 */
export interface ConversationRecord {
  id: string;
  /** The project folder, or "" with no folder open. */
  project: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  /** The connection of the latest turn, or the one the conversation was set to. */
  connectionId: string | null;
  model: string;
  items: AgentItem[];
  /** API turns, kept in a form every API provider can read. */
  history: Turn[];
  /** How many items `history` covers; later items came from a CLI and are carried. */
  historyItems: number;
  /** Each CLI connection's session in this conversation, to resume. */
  sessions: Record<string, string>;
  /** How many items each CLI session has seen. */
  sessionItems: Record<string, number>;
  /** What the conversation started from, frozen for its whole life. */
  standingText: string | null;
  context: ContextSize | null;
  retired: boolean;
  previousId: string | null;
  previousTitle: string | null;
  /** A summary from /compact on an API connection, sent ahead of the next message in
   *  place of the history it replaced. */
  summary: string | null;
}

interface Index {
  /** The project's live conversation. */
  current: string | null;
  conversations: ConversationSummary[];
}

/** Conversations kept per project; the oldest go beyond this. */
const KEEP = 200;

export function summaryOf(record: ConversationRecord): ConversationSummary {
  return {
    id: record.id,
    title: record.title,
    createdAt: record.createdAt,
    updatedAt: record.updatedAt,
    connectionId: record.connectionId,
    model: record.model,
    context: record.context,
    retired: record.retired,
    previousId: record.previousId,
    previousTitle: record.previousTitle,
    standingText: record.standingText,
    turns: record.items.filter((item) => item.kind === 'user').length,
  };
}

/** A title from the first message: its first line, cut at a word. */
export function titleFrom(text: string): string {
  const line = text.trim().split('\n')[0]!.replace(/\s+/g, ' ');
  if (line.length <= 60) return line || 'New conversation';
  const cut = line.slice(0, 60);
  const space = cut.lastIndexOf(' ');
  return `${space > 30 ? cut.slice(0, space) : cut}…`;
}

export function newRecord(
  project: string,
  fields: Partial<ConversationRecord> = {},
): ConversationRecord {
  const now = new Date().toISOString();
  return {
    id: randomUUID(),
    project,
    title: 'New conversation',
    createdAt: now,
    updatedAt: now,
    connectionId: null,
    model: '',
    items: [],
    history: [],
    historyItems: 0,
    sessions: {},
    sessionItems: {},
    standingText: null,
    context: null,
    retired: false,
    previousId: null,
    previousTitle: null,
    summary: null,
    ...fields,
  };
}

function projectKey(project: string): string {
  const folded =
    process.platform === 'win32' || process.platform === 'darwin' ? project.toLowerCase() : project;
  return project ? createHash('sha256').update(folded).digest('hex').slice(0, 20) : 'no-folder';
}

async function writeAtomic(path: string, text: string): Promise<void> {
  const temporary = `${path}.${randomUUID().slice(0, 8)}.tmp`;
  await writeFile(temporary, text, 'utf8');
  await rename(temporary, path);
}

export class ConversationStore {
  private writing = new Map<string, Promise<void>>();

  constructor(private readonly root: string) {}

  private folder(project: string): string {
    return join(this.root, projectKey(project));
  }

  /** Runs writes to one project one after another. */
  private queue(project: string, work: () => Promise<void>): Promise<void> {
    const key = projectKey(project);
    const next = (this.writing.get(key) ?? Promise.resolve()).then(work, work);
    this.writing.set(
      key,
      next.catch(() => undefined),
    );
    return next;
  }

  private async index(project: string): Promise<Index> {
    try {
      const parsed = JSON.parse(
        await readFile(join(this.folder(project), 'index.json'), 'utf8'),
      ) as Index;
      return {
        current: parsed.current ?? null,
        conversations: Array.isArray(parsed.conversations) ? parsed.conversations : [],
      };
    } catch {
      return { current: null, conversations: [] };
    }
  }

  async list(project: string): Promise<ConversationSummary[]> {
    return (await this.index(project)).conversations;
  }

  async currentId(project: string): Promise<string | null> {
    return (await this.index(project)).current;
  }

  async load(project: string, id: string): Promise<ConversationRecord | null> {
    if (!/^[0-9a-f-]{36}$/i.test(id)) return null;
    try {
      const record = JSON.parse(
        await readFile(join(this.folder(project), `${id}.json`), 'utf8'),
      ) as ConversationRecord;
      return { ...newRecord(project), ...record, project };
    } catch {
      return null;
    }
  }

  /** Writes a conversation and its line in the index; `current` makes it the live one. */
  save(record: ConversationRecord, options: { current?: boolean } = {}): Promise<void> {
    return this.queue(record.project, async () => {
      const folder = this.folder(record.project);
      await mkdir(folder, { recursive: true });
      await writeAtomic(join(folder, `${record.id}.json`), JSON.stringify(record));
      const index = await this.index(record.project);
      const rest = index.conversations.filter((entry) => entry.id !== record.id);
      const conversations = [summaryOf(record), ...rest].sort((a, b) =>
        b.updatedAt.localeCompare(a.updatedAt),
      );
      const dropped = conversations.slice(KEEP);
      const next: Index = {
        current: options.current ? record.id : index.current,
        conversations: conversations.slice(0, KEEP),
      };
      await writeAtomic(join(folder, 'index.json'), JSON.stringify(next));
      for (const entry of dropped) {
        await rm(join(folder, `${entry.id}.json`), { force: true });
      }
    });
  }

  remove(project: string, id: string): Promise<void> {
    return this.queue(project, async () => {
      const folder = this.folder(project);
      const index = await this.index(project);
      const next: Index = {
        current: index.current === id ? null : index.current,
        conversations: index.conversations.filter((entry) => entry.id !== id),
      };
      await mkdir(folder, { recursive: true });
      await writeAtomic(join(folder, 'index.json'), JSON.stringify(next));
      await rm(join(folder, `${id}.json`), { force: true });
    });
  }

  setCurrent(project: string, id: string | null): Promise<void> {
    return this.queue(project, async () => {
      const folder = this.folder(project);
      const index = await this.index(project);
      await mkdir(folder, { recursive: true });
      await writeAtomic(join(folder, 'index.json'), JSON.stringify({ ...index, current: id }));
    });
  }
}
