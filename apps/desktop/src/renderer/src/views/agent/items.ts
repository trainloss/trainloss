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
  // TrainLoss's app tools, also reached by Claude Code and Codex.
  list_models: 'List models',
  describe_model: 'Describe model',
  get_view: 'Check the view',
  open_model: 'Open model',
  change_architecture: 'Change architecture',
  reset_architecture: 'Reset architecture',
  list_papers: 'List papers',
  read_paper: 'Read paper',
  open_paper: 'Open paper',
  model_entry_format: 'Read entry format',
  save_model_entry: 'Save model entry',
  delete_model_entry: 'Delete model entry',
  search_hub: 'Search Hugging Face',
  describe_dataset: 'Describe dataset',
  download_from_hub: 'Download',
  show_in_search: 'Show in Search',
  // Claude Code's and Codex's own tools.
  Read: 'Read file',
  Write: 'Write file',
  Edit: 'Edit file',
  MultiEdit: 'Edit file',
  NotebookEdit: 'Edit notebook',
  Bash: 'Run command',
  Shell: 'Run command',
  Grep: 'Search files',
  Glob: 'Find files',
  LS: 'List files',
  WebFetch: 'Fetch page',
  WebSearch: 'Search the web',
  'Web search': 'Search the web',
  TodoWrite: 'Update plan',
  Task: 'Subagent',
  Agent: 'Subagent',
};

/** Claude Code names a tool from an MCP server mcp__<server>__<tool>. */
const TRAINLOSS_MCP = 'mcp__trainloss__';

export function toolLabel(name: string): string {
  const bare = name.startsWith(TRAINLOSS_MCP) ? name.slice(TRAINLOSS_MCP.length) : name;
  return TOOL_LABELS[bare] ?? bare;
}

export const STATUS_LABELS: Record<ToolStatus, string> = {
  approval: 'Waiting for approval',
  running: 'Running',
  done: '',
  error: 'Failed',
  denied: 'Denied',
};

export const EMPTY_AGENT: AgentState = {
  conversation: null,
  choice: { connectionId: null, model: '' },
  items: [],
  running: false,
  status: null,
  waiting: null,
  earlier: null,
};

/** Adds and replaces items by id, keeping their order. */
export function applyUpdate(state: AgentState, update: AgentUpdate): AgentState {
  if (update.state) return applyUpdate(update.state, { ...update, state: undefined });
  let items = state.items;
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
  return {
    ...state,
    items,
    running: update.running ?? state.running,
    ...(update.conversation !== undefined ? { conversation: update.conversation } : {}),
    ...(update.choice !== undefined ? { choice: update.choice } : {}),
    ...(update.status !== undefined ? { status: update.status } : {}),
    ...(update.waiting !== undefined ? { waiting: update.waiting } : {}),
  };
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
