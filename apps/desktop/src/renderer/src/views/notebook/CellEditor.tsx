import {
  autocompletion,
  closeBrackets,
  closeBracketsKeymap,
  completionKeymap,
} from '@codemirror/autocomplete';
import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands';
import { markdown } from '@codemirror/lang-markdown';
import { python } from '@codemirror/lang-python';
import { bracketMatching, indentOnInput, indentUnit } from '@codemirror/language';
import { highlightSelectionMatches, searchKeymap } from '@codemirror/search';
import { EditorState, Prec, type Extension } from '@codemirror/state';
import { drawSelection, EditorView, keymap } from '@codemirror/view';
import { useEffect, useRef } from 'react';
import { editorHighlighting, editorTheme } from '../../editor/theme';
import { setting } from '../../state/settings';
import type { CellType } from './nbformat';
import styles from './NotebookEditor.module.css';
import { editSource, useNotebooks } from './store';

/** Keys that run cells. Each returns true when it handled the key. */
export interface CellKeys {
  run(): boolean;
  runAndAdvance(): boolean;
  runAndInsert(): boolean;
  leave(): boolean;
}

/**
 * Editor states outlive their views, so undo history survives switching tabs. Views are
 * kept to move focus between cells. A stored state's key bindings reach the mounted
 * cell's handlers through `handlers`.
 */
const states = new Map<string, { type: CellType; state: EditorState }>();
const views = new Map<string, EditorView>();
const handlers = new Map<string, { current: { keys: CellKeys } }>();

// States of cells that were deleted or whose notebook closed are not needed again.
useNotebooks.subscribe((state, previous) => {
  if (state.open === previous.open || !states.size) return;
  const present = new Set(
    Object.values(state.open).flatMap((open) => open.notebook.cells.map((cell) => cell.key)),
  );
  for (const key of states.keys()) {
    if (!present.has(key)) states.delete(key);
  }
});

export function focusCell(key: string): void {
  requestAnimationFrame(() => {
    const view = views.get(key);
    if (!view) return;
    view.focus();
    view.dom.scrollIntoView({ block: 'nearest' });
  });
}

const cellTheme = EditorView.theme({
  '&': { height: 'auto', backgroundColor: 'transparent' },
  '&.cm-focused': { outline: 'none' },
  '.cm-content': { padding: '8px 0' },
  '.cm-line': { padding: '0 10px' },
  // The cell grows to fit its lines, and a long line scrolls inside the cell.
  '.cm-scroller': { overflowX: 'auto', overflowY: 'visible' },
});

function extensions(type: CellType, cellKey: string): Extension[] {
  const language = type === 'code' ? python() : type === 'markdown' ? markdown() : [];
  const keys = () => handlers.get(cellKey)?.current.keys;
  return [
    Prec.highest(
      keymap.of([
        { key: 'Shift-Enter', run: () => keys()?.runAndAdvance() ?? false },
        { key: 'Mod-Enter', run: () => keys()?.run() ?? false },
        { key: 'Alt-Enter', run: () => keys()?.runAndInsert() ?? false },
        { key: 'Escape', run: () => keys()?.leave() ?? false },
      ]),
    ),
    history(),
    drawSelection(),
    indentOnInput(),
    indentUnit.of('    '),
    EditorState.tabSize.of(4),
    bracketMatching(),
    closeBrackets(),
    autocompletion({ activateOnTyping: type === 'code' }),
    highlightSelectionMatches(),
    editorHighlighting,
    editorTheme,
    Prec.highest(cellTheme),
    setting('editor.wordWrap') || type !== 'code' ? EditorView.lineWrapping : [],
    keymap.of([
      indentWithTab,
      ...closeBracketsKeymap,
      ...defaultKeymap,
      ...searchKeymap,
      ...historyKeymap,
      ...completionKeymap,
    ]),
    language,
  ];
}

export function CellEditor({
  path,
  cellKey,
  type,
  source,
  keys,
  onFocus,
}: {
  path: string;
  cellKey: string;
  type: CellType;
  source: string;
  keys: CellKeys;
  onFocus(): void;
}) {
  const host = useRef<HTMLDivElement>(null);
  // The handlers change with each render; the editor reads the latest through this ref.
  const latest = useRef({ keys, onFocus });
  useEffect(() => {
    latest.current = { keys, onFocus };
  });

  useEffect(() => {
    const element = host.current;
    if (!element) return;
    const stored = states.get(cellKey);
    const state =
      stored && stored.type === type && stored.state.doc.toString() === source
        ? stored.state
        : EditorState.create({ doc: source, extensions: extensions(type, cellKey) });
    const view = new EditorView({
      state,
      parent: element,
      dispatch: (transaction, editorView) => {
        editorView.update([transaction]);
        states.set(cellKey, { type, state: editorView.state });
        if (transaction.docChanged) editSource(path, cellKey, editorView.state.doc.toString());
      },
    });
    states.set(cellKey, { type, state: view.state });
    views.set(cellKey, view);
    handlers.set(cellKey, latest);
    const focus = () => latest.current.onFocus();
    view.contentDOM.addEventListener('focus', focus);
    return () => {
      view.contentDOM.removeEventListener('focus', focus);
      states.set(cellKey, { type, state: view.state });
      if (views.get(cellKey) === view) views.delete(cellKey);
      if (handlers.get(cellKey) === latest) handlers.delete(cellKey);
      view.destroy();
    };
    // The editor owns the text once mounted; `source` only seeds it.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, cellKey, type]);

  return <div ref={host} className={styles.source} />;
}
