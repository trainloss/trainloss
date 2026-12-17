import type { AgentItem, AgentState, AgentUpdate, ToolStatus } from '@shared/agent';

const TOOL_LABELS: Record<string, string> = {
  list_files: 'List files',
  read_file: 'Read file',
  search_files: 'Search files',
  write_file: 'Write file',
  edit_file: 'Edit file',
  run_command: 'Run command',
  inspect_model: 'Inspect model',
  read_run: 'Read run',
};

export function toolLabel(name: string): string {
  return TOOL_LABELS[name] ?? name;
}

export const STATUS_LABELS: Record<ToolStatus, string> = {
  approval: 'Waiting for approval',
  running: 'Running',
  done: '',
  error: 'Failed',
  denied: 'Denied',
};

/** Adds and replaces items by id, keeping their order. */
export function applyUpdate(state: AgentState, update: AgentUpdate): AgentState {
  let items = update.reset ? [] : state.items;
  if (update.items?.length) {
    items = [...items];
    const positions = new Map(items.map((item, index) => [item.id, index]));
    for (const item of update.items) {
      const at = positions.get(item.id);
      if (at === undefined) {
        positions.set(item.id, items.length);
        items.push(item);
      } else {
        items[at] = item;
      }
    }
  }
  return { items, running: update.running ?? state.running };
}

/** True while the agent works with nothing on screen showing progress. */
export function isWaiting(items: AgentItem[], running: boolean): boolean {
  if (!running) return false;
  const last = items[items.length - 1];
  if (!last) return true;
  switch (last.kind) {
    case 'assistant':
      return !last.text;
    case 'tool':
      return last.status !== 'approval' && last.status !== 'running';
    default:
      return true;
  }
}

export interface DiffLine {
  kind: 'same' | 'removed' | 'added';
  text: string;
}

/** The lines of an edit, with lines that both sides share at the start and end kept. */
export function editLines(oldText: string, newText: string): DiffLine[] {
  const before = oldText.split('\n');
  const after = newText.split('\n');
  let start = 0;
  while (start < before.length && start < after.length && before[start] === after[start]) {
    start += 1;
  }
  let end = 0;
  while (
    end < before.length - start &&
    end < after.length - start &&
    before[before.length - 1 - end] === after[after.length - 1 - end]
  ) {
    end += 1;
  }
  return [
    ...before.slice(0, start).map((text) => ({ kind: 'same' as const, text })),
    ...before.slice(start, before.length - end).map((text) => ({ kind: 'removed' as const, text })),
    ...after.slice(start, after.length - end).map((text) => ({ kind: 'added' as const, text })),
    ...before.slice(before.length - end).map((text) => ({ kind: 'same' as const, text })),
  ];
}
