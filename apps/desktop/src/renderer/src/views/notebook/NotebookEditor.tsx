import {
  ArrowDown,
  ArrowUp,
  Eraser,
  FastForward,
  Play,
  Plus,
  RotateCcw,
  Square,
  Trash2,
  Undo2,
} from 'lucide-react';
import { memo, useEffect, useMemo, useRef } from 'react';
import { formatBinding, matchesBinding } from '../../commands/keybindings';
import { dirname } from '../../lib/paths';
import { useEngine } from '../../state/engine';
import { notifyError } from '../../state/notifications';
import { useStatus } from '../../state/status';
import { useTabScroll } from '../../state/tab-memory';
import { Button } from '../../ui/Button';
import { EmptyState } from '../../ui/EmptyState';
import { modalOpen } from '../../ui/modal';
import { IconButton } from '../../ui/IconButton';
import { InstallButton } from '../model/InstallButton';
import { cellsCode, ModelBanner } from '../model/ModelBanner';
import { CellEditor, focusCell, type CellKeys } from './CellEditor';
import type { Cell, CellType } from './nbformat';
import styles from './NotebookEditor.module.css';
import { Outputs } from './Outputs';
import { QuestionRow } from './QuestionRow';
import { renderMarkdown } from './render';
import { RichHtml } from './RichHtml';
import {
  answerQuestion,
  clearOutputs,
  deleteCell,
  insertCell,
  interruptKernel,
  loadNotebook,
  moveCell,
  restartKernel,
  restoreCell,
  runAll,
  runCells,
  selectCell,
  setCellType,
  setEditing,
  useNotebooks,
  type KernelState,
  type Question,
} from './store';

const CELL_TYPES: { id: CellType; label: string }[] = [
  { id: 'code', label: 'Code' },
  { id: 'markdown', label: 'Markdown' },
  { id: 'raw', label: 'Raw' },
];

const UNDO = 'Mod+Z';

function run(promise: Promise<void>): void {
  promise.catch(notifyError);
}

/** Runs a cell, then selects the next one, adding a code cell after the last. */
function runAndAdvance(path: string, key: string): void {
  run(runCells(path, [key]));
  const open = useNotebooks.getState().open[path];
  if (!open) return;
  const cells = open.notebook.cells;
  const next = cells[cells.findIndex((cell) => cell.key === key) + 1];
  const target = next?.key ?? insertCell(path, 'code', key);
  if (!target) return;
  selectCell(path, target);
  focusCell(target);
}

function runAndInsert(path: string, key: string): void {
  run(runCells(path, [key]));
  const added = insertCell(path, 'code', key);
  if (added) focusCell(added);
}

function restore(path: string): void {
  const key = restoreCell(path);
  if (key) focusCell(key);
}

/** Whether a key press goes into text, where undo belongs to the text. */
function isTyping(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLElement &&
    (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName))
  );
}

function MarkdownView({ cell, folder, onEdit }: { cell: Cell; folder: string; onEdit(): void }) {
  const html = useMemo(
    () => renderMarkdown(cell.source, cell.extra['attachments']),
    [cell.source, cell.extra],
  );
  return (
    <RichHtml html={html} folder={folder} className={styles.markdown} onDoubleClick={onEdit} />
  );
}

interface CellProps {
  path: string;
  cell: Cell;
  first: boolean;
  last: boolean;
  selected: boolean;
  editing: boolean;
  running: 'queued' | 'running' | undefined;
  /** What the cell waits for the user to answer. */
  question: Question | null;
}

const CellView = memo(function CellView({
  path,
  cell,
  first,
  last,
  selected,
  editing,
  running,
  question,
}: CellProps) {
  const key = cell.key;
  const folder = dirname(path);
  const keys: CellKeys = {
    run: () => {
      run(runCells(path, [key]));
      return true;
    },
    runAndAdvance: () => {
      runAndAdvance(path, key);
      return true;
    },
    runAndInsert: () => {
      runAndInsert(path, key);
      return true;
    },
    leave: () => {
      (document.activeElement as HTMLElement | null)?.blur();
      return true;
    },
  };
  const showSource = cell.type !== 'markdown' || editing || !cell.source.trim();
  const prompt = cell.type === 'code' ? `[${running ? '*' : (cell.executionCount ?? ' ')}]` : null;

  return (
    <div
      className={styles.cell}
      data-selected={selected || undefined}
      data-type={cell.type}
      onMouseDown={() => selectCell(path, key)}
    >
      <div className={styles.prompt} aria-label={running ? 'Running' : undefined}>
        {prompt}
      </div>
      <div className={styles.body}>
        {showSource ? (
          <CellEditor
            path={path}
            cellKey={key}
            type={cell.type}
            source={cell.source}
            keys={keys}
            onFocus={() => selectCell(path, key)}
          />
        ) : (
          <MarkdownView
            cell={cell}
            folder={folder}
            onEdit={() => {
              setEditing(path, key, true);
              focusCell(key);
            }}
          />
        )}
        {cell.type === 'code' && cell.outputs.length ? (
          <Outputs outputs={cell.outputs} folder={folder} />
        ) : null}
        {question ? (
          <QuestionRow question={question} onAnswer={(text) => run(answerQuestion(path, text))} />
        ) : null}
      </div>
      <div className={styles.cellActions}>
        {cell.type !== 'raw' ? (
          <IconButton
            label={cell.type === 'code' ? 'Run cell' : 'Show Markdown'}
            size="sm"
            onClick={() => run(runCells(path, [key]))}
          >
            <Play size={13} strokeWidth={1.8} />
          </IconButton>
        ) : null}
        <select
          className={styles.typeSelect}
          aria-label="Cell type"
          value={cell.type}
          disabled={Boolean(running)}
          onChange={(event) => setCellType(path, key, event.target.value as CellType)}
        >
          {CELL_TYPES.map((type) => (
            <option key={type.id} value={type.id}>
              {type.label}
            </option>
          ))}
        </select>
        <IconButton
          label="Move up"
          size="sm"
          disabled={first}
          onClick={() => moveCell(path, key, -1)}
        >
          <ArrowUp size={13} strokeWidth={1.8} />
        </IconButton>
        <IconButton
          label="Move down"
          size="sm"
          disabled={last}
          onClick={() => moveCell(path, key, 1)}
        >
          <ArrowDown size={13} strokeWidth={1.8} />
        </IconButton>
        <IconButton
          label="Delete cell"
          size="sm"
          disabled={Boolean(running)}
          onClick={() => deleteCell(path, key)}
        >
          <Trash2 size={13} strokeWidth={1.8} />
        </IconButton>
      </div>
    </div>
  );
});

const STATUS_LABELS: Record<KernelState['status'], string> = {
  off: 'Not started',
  starting: 'Starting',
  idle: 'Idle',
  restarting: 'Restarting',
};

function AddCell({ path, after }: { path: string; after: string | null }) {
  const add = (type: CellType) => {
    const key = insertCell(path, type, after);
    if (key) focusCell(key);
  };
  return (
    <div className={styles.add}>
      <Button onClick={() => add('code')}>
        <Plus size={13} strokeWidth={1.8} />
        Code
      </Button>
      <Button onClick={() => add('markdown')}>
        <Plus size={13} strokeWidth={1.8} />
        Markdown
      </Button>
    </div>
  );
}

export function NotebookEditor({ path }: { path: string }) {
  const open = useNotebooks((state) => state.open[path]);
  const error = useNotebooks((state) => state.errors[path]);
  const enginePython = useEngine((state) => state.pythonVersion);

  useEffect(() => {
    void loadNotebook(path);
    useStatus.setState({ language: 'Notebook' });
    return () => useStatus.setState({ language: null });
  }, [path]);
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (!matchesBinding(event, UNDO) || isTyping(event.target) || modalOpen()) return;
      event.preventDefault();
      restore(path);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [path]);
  const cellList = useRef<HTMLDivElement>(null);
  useTabScroll(cellList, open !== undefined);
  const notebookCells = open?.notebook.cells;
  const modelCode = useMemo(() => (notebookCells ? cellsCode(notebookCells) : ''), [notebookCells]);

  if (error) return <EmptyState message={error} />;
  if (!open) return null;

  const { kernel, running, notebook } = open;
  const busy = Object.keys(running).length > 0;
  const status = open.question
    ? 'Waiting for input'
    : kernel.status === 'idle' && busy
      ? 'Busy'
      : STATUS_LABELS[kernel.status];
  const python = kernel.python ?? enginePython;
  const cells = notebook.cells;

  return (
    <div className={styles.editor}>
      <div className={styles.toolbar} role="toolbar" aria-label="Notebook">
        <IconButton label="Run all" size="sm" onClick={() => run(runAll(path))}>
          <FastForward size={14} strokeWidth={1.8} />
        </IconButton>
        <IconButton
          label="Interrupt"
          size="sm"
          disabled={!kernel.id || !busy}
          onClick={() => run(interruptKernel(path))}
        >
          <Square size={12} strokeWidth={2} />
        </IconButton>
        <IconButton
          label="Restart kernel"
          size="sm"
          disabled={!kernel.id || kernel.status === 'restarting'}
          onClick={() => run(restartKernel(path))}
        >
          <RotateCcw size={13} strokeWidth={1.8} />
        </IconButton>
        <IconButton label="Clear all outputs" size="sm" onClick={() => clearOutputs(path)}>
          <Eraser size={13} strokeWidth={1.8} />
        </IconButton>
        <IconButton
          label="Restore deleted cell"
          keys={formatBinding(UNDO)}
          size="sm"
          disabled={!open.deleted.length}
          onClick={() => restore(path)}
        >
          <Undo2 size={13} strokeWidth={1.8} />
        </IconButton>
        <span className={styles.kernel}>
          {python ? `Python ${python}` : 'Python'}
          <span className={styles.kernelState} data-state={busy ? 'busy' : kernel.status}>
            {status}
          </span>
        </span>
      </div>
      <ModelBanner path={path} code={modelCode} />
      {kernel.error ? (
        <div className={styles.kernelError}>
          <p>{kernel.error.message}</p>
          <InstallButton packages={kernel.error.missingPackages} />
        </div>
      ) : null}
      <div ref={cellList} className={styles.cells}>
        {cells.map((cell, index) => (
          <CellView
            key={cell.key}
            path={path}
            cell={cell}
            first={index === 0}
            last={index === cells.length - 1}
            selected={open.selected === cell.key}
            editing={Boolean(open.editing[cell.key])}
            running={running[cell.key]}
            question={open.question?.cell === cell.key ? open.question : null}
          />
        ))}
        <AddCell path={path} after={cells[cells.length - 1]?.key ?? null} />
      </div>
    </div>
  );
}
