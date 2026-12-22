import {
  autocompletion,
  closeBrackets,
  closeBracketsKeymap,
  completionKeymap,
} from '@codemirror/autocomplete';
import { defaultKeymap, history, historyKeymap, indentWithTab } from '@codemirror/commands';
import {
  bracketMatching,
  foldGutter,
  foldKeymap,
  indentOnInput,
  indentUnit,
} from '@codemirror/language';
import { highlightSelectionMatches, searchKeymap } from '@codemirror/search';
import { Compartment, EditorState, type Extension } from '@codemirror/state';
import {
  crosshairCursor,
  drawSelection,
  dropCursor,
  EditorView,
  highlightActiveLine,
  highlightActiveLineGutter,
  highlightSpecialChars,
  keymap,
  lineNumbers,
  rectangularSelection,
} from '@codemirror/view';
import { useEffect, useRef, useState } from 'react';
import { ModelBanner } from '../views/model/ModelBanner';
import { errorMessage, invoke } from '../lib/bridge';
import { editorId, useEditors } from '../state/editors';
import { setting, useSettings } from '../state/settings';
import { useStatus } from '../state/status';
import { EmptyState } from '../ui/EmptyState';
import styles from './CodeEditor.module.css';
import { attachView, detachView, getDocument, isDirty, markSaved, storeState } from './documents';
import { languageFor } from './languages';
import { editorHighlighting, editorTheme } from './theme';

const wrapping = new Compartment();

function wrapExtension(enabled: boolean): Extension {
  return enabled ? EditorView.lineWrapping : [];
}

function baseExtensions(indent: string): Extension[] {
  return [
    wrapping.of(wrapExtension(setting('editor.wordWrap'))),
    lineNumbers(),
    highlightActiveLineGutter(),
    highlightSpecialChars(),
    history(),
    foldGutter(),
    drawSelection(),
    dropCursor(),
    EditorState.allowMultipleSelections.of(true),
    indentOnInput(),
    indentUnit.of(indent),
    EditorState.tabSize.of(indent.length),
    editorHighlighting,
    bracketMatching(),
    closeBrackets(),
    autocompletion({ activateOnTyping: true }),
    rectangularSelection(),
    crosshairCursor(),
    highlightActiveLine(),
    highlightSelectionMatches(),
    editorTheme,
    keymap.of([
      indentWithTab,
      ...closeBracketsKeymap,
      ...defaultKeymap,
      ...searchKeymap,
      ...historyKeymap,
      ...foldKeymap,
      ...completionKeymap,
    ]),
  ];
}

function reportCursor(state: EditorState) {
  const range = state.selection.main;
  const line = state.doc.lineAt(range.head);
  useStatus.setState({
    cursor: {
      line: line.number,
      column: range.head - line.from + 1,
      selected: Math.abs(range.to - range.from),
    },
  });
}

export function CodeEditor({ path }: { path: string }) {
  const host = useRef<HTMLDivElement>(null);
  const [error, setError] = useState<string | null>(null);
  // Python files are read for models to open in the model view.
  const python = /\.py$/i.test(path);
  const [pythonText, setPythonText] = useState<string | null>(null);

  useEffect(() => {
    const element = host.current;
    if (!element) return;
    let view: EditorView | null = null;
    let cancelled = false;
    const tabId = editorId({ kind: 'file', path });
    const language = languageFor(path);
    let textTimer: ReturnType<typeof setTimeout> | null = null;

    const mount = async () => {
      let state = getDocument(path)?.state ?? null;
      if (!state) {
        const file = await invoke('fs:read', path);
        const languageSupport = language.load ? await language.load() : [];
        // The tab may have closed or changed while the file was being read.
        if (cancelled) return;
        state = EditorState.create({
          doc: file.text,
          extensions: [baseExtensions(language.indent), languageSupport],
        });
        markSaved(path, state.doc, file.mtimeMs, file.text);
        storeState(path, state);
      }

      view = new EditorView({
        state,
        parent: element,
        dispatch: (transaction, editorView) => {
          editorView.update([transaction]);
          storeState(path, editorView.state);
          if (transaction.docChanged) {
            useEditors.getState().setDirty(tabId, isDirty(path));
            if (python) {
              if (textTimer) clearTimeout(textTimer);
              textTimer = setTimeout(() => setPythonText(editorView.state.doc.toString()), 600);
            }
          }
          if (transaction.docChanged || transaction.selection) reportCursor(editorView.state);
        },
      });
      attachView(path, view);
      if (python) setPythonText(state.doc.toString());
      // The stored state may predate a change to the wrap setting.
      view.dispatch({ effects: wrapping.reconfigure(wrapExtension(setting('editor.wordWrap'))) });
      useStatus.setState({ language: language.name });
      reportCursor(state);
      view.focus();
    };

    const unsubscribe = useSettings.subscribe((next, previous) => {
      const wrap = next.values['editor.wordWrap'];
      if (view && wrap !== previous.values['editor.wordWrap']) {
        view.dispatch({ effects: wrapping.reconfigure(wrapExtension(wrap)) });
      }
    });

    mount().catch((reason: unknown) => {
      if (!cancelled) setError(errorMessage(reason));
    });

    return () => {
      cancelled = true;
      if (textTimer) clearTimeout(textTimer);
      unsubscribe();
      if (view) {
        storeState(path, view.state);
        detachView(path, view);
        view.destroy();
      }
      useStatus.setState({ cursor: null, language: null });
    };
  }, [path, python]);

  if (error) return <EmptyState message={error} />;
  if (!python) return <div ref={host} className={styles.editor} />;
  return (
    <div className={styles.stack}>
      {pythonText ? <ModelBanner path={path} code={pythonText} /> : null}
      <div className={styles.below}>
        <div ref={host} className={styles.editor} />
      </div>
    </div>
  );
}
