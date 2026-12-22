import { spawn } from 'node:child_process';
import { mkdir, readdir, stat, writeFile } from 'node:fs/promises';
import { dirname, join, relative, resolve } from 'node:path';
import { STEP_FIELDS } from '@shared/runs';
import { SKIP_DIRS } from '../models/local';
import { inspectModel } from '../models';
import { killTree } from '../process';
import { readRun } from '../runs';
import { getSetting } from '../settings';
import { commandInvocation, shellCommand } from '../shell';
import { terminalEnv } from '../terminal';
import { currentWorkspace, readTextFile, workspacePath, writeTextFile } from '../workspace';
import { replaceOnce, toolSchema } from './input';
import type { Tool } from './types';

const MAX_READ_LINES = 2000;
const MAX_LIST = 500;
const MAX_MATCHES = 200;
const MAX_SEARCH_FILES = 5000;
const MAX_SEARCH_BYTES = 1024 * 1024;
const COMMAND_TIMEOUT_MS = 120_000;
const MAX_COMMAND_OUTPUT = 30_000;

/** A tool's input schema: flat properties, each with a type and what it is for. */
const schema = toolSchema;

function root(): string {
  const workspace = currentWorkspace();
  if (!workspace) throw new Error('No folder is open');
  return workspace.root;
}

/** Resolves a path the model gave, relative to the open folder, and keeps it inside. */
async function resolvePath(path: unknown): Promise<string> {
  const base = root();
  return workspacePath(resolve(base, typeof path === 'string' && path ? path : '.'));
}

function display(path: string): string {
  return relative(root(), path).replaceAll('\\', '/') || '.';
}

const listFiles: Tool = {
  name: 'list_files',
  description:
    'Lists the files and folders in a folder of the project. Call it to see what a folder holds before reading files in it.',
  schema: schema(
    {
      path: {
        type: 'string',
        description: 'Folder relative to the project root. Defaults to the root.',
      },
    },
    [],
  ),
  needsApproval: false,
  subject: 'path',
  async run(input) {
    const folder = await resolvePath(input['path']);
    const entries = await readdir(folder, { withFileTypes: true });
    const names = entries
      .filter((entry) => entry.name !== '.git')
      .map((entry) => (entry.isDirectory() ? `${entry.name}/` : entry.name))
      .sort((a, b) => a.localeCompare(b));
    const shown = names.slice(0, MAX_LIST);
    const more =
      names.length > shown.length ? `\n[${names.length - shown.length} more entries]` : '';
    return shown.length ? `${shown.join('\n')}${more}` : 'The folder is empty.';
  },
};

const readFile: Tool = {
  name: 'read_file',
  description: `Reads a text file of the project with line numbers, up to ${MAX_READ_LINES} lines at a time. Call it before editing a file.`,
  schema: schema(
    {
      path: { type: 'string', description: 'File relative to the project root.' },
      start_line: { type: 'integer', description: 'First line to read, from 1.' },
      end_line: { type: 'integer', description: 'Last line to read.' },
    },
    ['path'],
  ),
  needsApproval: false,
  subject: 'path',
  async run(input) {
    const path = await resolvePath(input['path']);
    const { text } = await readTextFile(path);
    const lines = text.split('\n');
    const start = Math.max(1, Number(input['start_line'] ?? 1));
    const end = Math.min(
      lines.length,
      Number(input['end_line'] ?? start + MAX_READ_LINES - 1),
      start + MAX_READ_LINES - 1,
    );
    const width = String(end).length;
    const body = lines
      .slice(start - 1, end)
      .map((line, index) => `${String(start + index).padStart(width)}  ${line.replace(/\r$/, '')}`)
      .join('\n');
    const rest = end < lines.length ? `\n[Lines ${end + 1} to ${lines.length} not shown]` : '';
    return `${body}${rest}`;
  },
};

const searchFiles: Tool = {
  name: 'search_files',
  description:
    'Searches the text files of the project for a regular expression, case-insensitively, and returns matching lines with their paths and line numbers. Call it to find where something is defined or used.',
  schema: schema(
    {
      pattern: { type: 'string', description: 'JavaScript regular expression.' },
      path: {
        type: 'string',
        description: 'Folder to search, relative to the project root. Defaults to the root.',
      },
    },
    ['pattern'],
  ),
  needsApproval: false,
  subject: 'pattern',
  async run(input) {
    let expression: RegExp;
    try {
      expression = new RegExp(String(input['pattern']), 'i');
    } catch {
      throw new Error('The pattern is not a valid regular expression');
    }
    const start = await resolvePath(input['path']);
    const matches: string[] = [];
    let files = 0;
    const walk = async (folder: string): Promise<void> => {
      if (matches.length >= MAX_MATCHES || files >= MAX_SEARCH_FILES) return;
      let entries;
      try {
        entries = await readdir(folder, { withFileTypes: true });
      } catch {
        return;
      }
      for (const entry of entries) {
        if (matches.length >= MAX_MATCHES) return;
        const path = join(folder, entry.name);
        if (entry.isDirectory()) {
          if (!SKIP_DIRS.has(entry.name) && !entry.name.startsWith('.')) await walk(path);
          continue;
        }
        if (!entry.isFile()) continue;
        files += 1;
        try {
          if ((await stat(path)).size > MAX_SEARCH_BYTES) continue;
          // Rejects binary files.
          const { text } = await readTextFile(path);
          text.split('\n').forEach((line, index) => {
            if (matches.length < MAX_MATCHES && expression.test(line)) {
              matches.push(`${display(path)}:${index + 1}: ${line.trim().slice(0, 300)}`);
            }
          });
        } catch {
          // Unreadable files are skipped.
        }
      }
    };
    await walk(start);
    if (!matches.length) return 'No matches.';
    return matches.length >= MAX_MATCHES
      ? `${matches.join('\n')}\n[Stopped at ${MAX_MATCHES} matches]`
      : matches.join('\n');
  },
};

const writeFileTool: Tool = {
  name: 'write_file',
  description:
    'Creates a file in the project, or replaces all of its contents. Prefer edit_file for changes to an existing file.',
  schema: schema(
    {
      path: { type: 'string', description: 'File relative to the project root.' },
      content: { type: 'string', description: 'The complete new contents.' },
    },
    ['path', 'content'],
  ),
  needsApproval: true,
  subject: 'path',
  async run(input) {
    const path = await resolvePath(input['path']);
    const content = String(input['content']);
    await mkdir(dirname(path), { recursive: true });
    await writeFile(path, content, 'utf8');
    return `Wrote ${content.split('\n').length} lines to ${display(path)}.`;
  },
};

const editFile: Tool = {
  name: 'edit_file',
  description:
    'Replaces one exact passage of a file with new text. old_text must occur exactly once in the file, including whitespace.',
  schema: schema(
    {
      path: { type: 'string', description: 'File relative to the project root.' },
      old_text: { type: 'string', description: 'The exact text to replace.' },
      new_text: { type: 'string', description: 'The replacement.' },
    },
    ['path', 'old_text', 'new_text'],
  ),
  needsApproval: true,
  subject: 'path',
  async run(input) {
    const path = await resolvePath(input['path']);
    const { text, encoding } = await readTextFile(path);
    // Files may use CRLF; the model sees and writes LF.
    const crlf = text.includes('\r\n');
    const normal = crlf ? text.replaceAll('\r\n', '\n') : text;
    let next = replaceOnce(normal, String(input['old_text']), String(input['new_text']));
    if (crlf) next = next.replaceAll('\n', '\r\n');
    await writeTextFile(path, next, encoding);
    return `Edited ${display(path)}.`;
  },
};

const runCommand: Tool = {
  name: 'run_command',
  description: `Runs a command line in the project folder with the user's shell and returns its output and exit code. Commands stop after ${COMMAND_TIMEOUT_MS / 1000} seconds; for training runs, tell the user to start them in the terminal instead.`,
  schema: schema({ command: { type: 'string', description: 'The command line.' } }, ['command']),
  needsApproval: true,
  subject: 'command',
  async run(input, signal) {
    const cwd = root();
    const invocation = commandInvocation(
      shellCommand(await getSetting('terminal.shell')),
      String(input['command']),
    );
    // Python writes UTF-8 to pipes only when asked to.
    const env = { ...(await terminalEnv()), PYTHONUTF8: '1' };
    const options = {
      cwd,
      env,
      windowsHide: true,
      // Commands that wait for input fail instead of waiting until the timeout.
      stdio: ['ignore', 'pipe', 'pipe'] as ['ignore', 'pipe', 'pipe'],
    };
    const child =
      'cmd' in invocation
        ? spawn(invocation.line, { ...options, shell: invocation.cmd })
        : spawn(invocation.file, invocation.args, {
            ...options,
            detached: process.platform !== 'win32',
          });
    let output = '';
    let dropped = 0;
    const append = (chunk: string) => {
      output += chunk;
      if (output.length > MAX_COMMAND_OUTPUT) {
        dropped += output.length - MAX_COMMAND_OUTPUT;
        output = output.slice(-MAX_COMMAND_OUTPUT);
      }
    };
    child.stdout.setEncoding('utf8').on('data', append);
    child.stderr.setEncoding('utf8').on('data', append);
    let reason: string | null = null;
    const stop = (why: string) => {
      reason = why;
      if (child.pid && child.exitCode === null) killTree(child.pid);
    };
    const timer = setTimeout(
      () => stop(`Stopped after ${COMMAND_TIMEOUT_MS / 1000} seconds`),
      COMMAND_TIMEOUT_MS,
    );
    const abort = () => stop('Stopped by the user');
    signal.addEventListener('abort', abort);
    try {
      const code = await new Promise<number | null>((done, fail) => {
        child.on('error', fail);
        child.on('close', (exit) => done(exit));
      });
      const status = reason ?? `Exit code ${code ?? 'unknown'}`;
      const head = dropped ? `[${dropped} earlier characters omitted]\n` : '';
      return `${head}${output.trimEnd() || '[No output]'}\n[${status}]`;
    } finally {
      clearTimeout(timer);
      signal.removeEventListener('abort', abort);
    }
  },
};

const MODEL_FIELDS = [
  'model_type',
  'architectures',
  'hidden_size',
  'intermediate_size',
  'num_hidden_layers',
  'num_attention_heads',
  'num_key_value_heads',
  'head_dim',
  'vocab_size',
  'max_position_embeddings',
  'rope_theta',
  'tie_word_embeddings',
  'torch_dtype',
  'dtype',
];

const inspectModelTool: Tool = {
  name: 'inspect_model',
  description:
    'Reads a model\'s configuration and safetensors headers without loading weights: architecture fields, parameter count, and tensor shapes. Give a model folder in the project, or "hf:<owner>/<name>" for a Hugging Face Hub repository.',
  schema: schema(
    {
      source: {
        type: 'string',
        description: 'Model folder relative to the project root, or hf:<owner>/<name>.',
      },
    },
    ['source'],
  ),
  needsApproval: false,
  subject: 'source',
  async run(input) {
    const raw = String(input['source']);
    const source = raw.startsWith('hf:') ? raw : await resolvePath(raw);
    const info = await inspectModel(source);
    const config: Record<string, unknown> = {};
    for (const field of MODEL_FIELDS) {
      if (info.config?.[field] !== undefined) config[field] = info.config[field];
    }
    const parameters = info.tensors.reduce(
      (sum, tensor) => sum + tensor.shape.reduce((product, size) => product * size, 1),
      0,
    );
    const tensors = info.tensors
      .slice(0, 40)
      .map((tensor) => `${tensor.name} ${tensor.dtype} [${tensor.shape.join(', ')}]`);
    return [
      `Model: ${info.name}`,
      `Parameters: ${parameters.toLocaleString('en-US')} in ${info.tensors.length} tensors`,
      `Tokenizer files: ${info.hasTokenizer ? 'yes' : 'no'}`,
      `Config: ${JSON.stringify(config)}`,
      'Tensors:',
      ...tensors,
      ...(info.tensors.length > tensors.length
        ? [`[${info.tensors.length - tensors.length} more tensors]`]
        : []),
    ].join('\n');
  },
};

interface MetricSummary {
  count: number;
  last: number;
  lastStep: number;
  /** The lowest finite value and its step, once there is one. */
  min: number;
  minStep: number | null;
  /** How many values are NaN or infinite, and the step of the first. */
  broken: number;
  brokenStep: number | null;
}

const readRunTool: Tool = {
  name: 'read_run',
  description:
    "Summarizes a training run's logged metrics: for each metric, the number of records, the latest value, the lowest value with its step, and from which step on there are NaN or infinite values. Give a metrics.jsonl or metrics.csv file, or a Hugging Face Trainer output folder.",
  schema: schema({ path: { type: 'string', description: 'Relative to the project root.' } }, [
    'path',
  ]),
  needsApproval: false,
  subject: 'path',
  async run(input) {
    const path = await resolvePath(input['path']);
    const metrics = new Map<string, MetricSummary>();
    let offset = 0;
    let records = 0;
    let stepField: string | null = null;
    for (let reads = 0; reads < 64; reads += 1) {
      const chunk = await readRun(path, offset);
      for (const row of chunk.rows) {
        stepField ??= STEP_FIELDS.find((field) => field in row) ?? null;
        const step = stepField ? (row[stepField] ?? records) : records;
        records += 1;
        for (const [name, value] of Object.entries(row)) {
          if (name === stepField) continue;
          let entry = metrics.get(name);
          if (!entry) {
            entry = {
              count: 0,
              last: value,
              lastStep: step,
              min: Infinity,
              minStep: null,
              broken: 0,
              brokenStep: null,
            };
            metrics.set(name, entry);
          }
          entry.count += 1;
          entry.last = value;
          entry.lastStep = step;
          if (!Number.isFinite(value)) {
            entry.broken += 1;
            entry.brokenStep ??= step;
          } else if (value < entry.min) {
            entry.min = value;
            entry.minStep = step;
          }
        }
      }
      offset = chunk.offset;
      if (!chunk.more) break;
    }
    if (!metrics.size) return 'The run has no records.';
    const label = stepField ?? 'record';
    return [
      `${records} records, x axis: ${label}`,
      ...[...metrics].map(([name, m]) =>
        [
          `${name}: ${m.count} values`,
          `latest ${m.last} at ${label} ${m.lastStep}`,
          ...(m.minStep === null ? [] : [`lowest ${m.min} at ${label} ${m.minStep}`]),
          ...(m.brokenStep === null
            ? []
            : [`${m.broken} NaN or infinite, the first at ${label} ${m.brokenStep}`]),
        ].join(', '),
      ),
    ].join('\n');
  },
};

export const TOOLS: Tool[] = [
  listFiles,
  readFile,
  searchFiles,
  writeFileTool,
  editFile,
  runCommand,
  inspectModelTool,
  readRunTool,
];
