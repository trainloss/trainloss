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
import { searchKeymap } from '@codemirror/search';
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
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ModelBanner } from '../views/model/ModelBanner';
import { errorMessage, invoke } from '../lib/bridge';
import { editorId, useEditors } from '../state/editors';
import { setting, useSettings } from '../state/settings';
import { useStatus } from '../state/status';
import { EmptyState } from '../ui/EmptyState';
import styles from './CodeEditor.module.css';
import {
  attachView,
  detachView,
  getDocument,
  isDirty,
  openDocument,
  storeScroll,
  storeState,
} from './documents';
import { languageFor, type LanguageInfo } from './languages';
import { find } from './find';
import { editorHighlighting, editorTheme } from './theme';

const wrapping = new Compartment();
const languageOf = new Compartment();

function wrapExtension(enabled: boolean): Extension {
  return enabled ? EditorView.lineWrapping : [];
}

/** What depends on the file's type: how it is colored and how far Tab indents. */
async function languageExtensions(language: LanguageInfo): Promise<Extension> {
  return [
    indentUnit.of(language.indent),
    EditorState.tabSize.of(language.indent.length),
    language.load ? await language.load() : [],
  ];
}

function baseExtensions(language: Extension): Extension[] {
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
    languageOf.of(language),
    editorHighlighting,
    bracketMatching(),
    closeBrackets(),
    autocompletion({ activateOnTyping: true }),
    rectangularSelection(),
    crosshairCursor(),
    highlightActiveLine(),
    find,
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
      const open = getDocument(path);
      let state: EditorState;
      if (!open) {
        const [file, extensions] = await Promise.all([
          invoke('fs:read', path),
          languageExtensions(language),
        ]);
        // The tab may have closed or changed while the file was being read.
        if (cancelled) return;
        state = EditorState.create({ doc: file.text, extensions: baseExtensions(extensions) });
        openDocument(path, state, file, language.name);
      } else if (open.language === language.name) {
        state = open.state;
      } else {
        // Renamed to another kind of file since it was opened.
        const extensions = await languageExtensions(language);
        if (cancelled) return;
        state = open.state.update({ effects: languageOf.reconfigure(extensions) }).state;
        open.language = language.name;
        storeState(path, state);
      }

      const scroll = getDocument(path)?.scroll;
      view = new EditorView({
        state,
        parent: element,
        ...(scroll ? { scrollTo: scroll } : {}),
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
      useStatus.setState({
        language: language.name,
        encoding: getDocument(path)?.encoding ?? null,
      });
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
      useStatus.setState({ cursor: null, language: null, encoding: null });
    };
  }, [path, python]);

  // Before the editor leaves the page: outside it, it is not scrolled anywhere.
  useLayoutEffect(() => () => storeScroll(path), [path]);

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
