import { HighlightStyle, syntaxHighlighting } from '@codemirror/language';
import { EditorView } from '@codemirror/view';
import { tags as t } from '@lezer/highlight';

/** Colors come from CSS variables so the editor follows the app theme. */
export const editorTheme = EditorView.theme({
  '&': {
    height: '100%',
    color: 'var(--ink)',
    backgroundColor: 'var(--bg)',
    fontSize: 'var(--editor-font-size, 13px)',
  },
  '.cm-scroller': {
    fontFamily: 'var(--font-mono)',
    fontVariantLigatures: 'var(--editor-ligatures, none)',
    lineHeight: '1.55',
  },
  '.cm-content': {
    caretColor: 'var(--ink)',
    padding: '8px 0',
  },
  '.cm-cursor, .cm-dropCursor': { borderLeftColor: 'var(--ink)' },
  '&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-selectionBackground, ::selection':
    { backgroundColor: 'var(--editor-selection)' },
  '.cm-activeLine': { backgroundColor: 'var(--editor-active-line)' },
  '.cm-gutters': {
    backgroundColor: 'var(--bg)',
    color: 'var(--ink-3)',
    border: 'none',
  },
  '.cm-activeLineGutter': { backgroundColor: 'transparent', color: 'var(--ink-2)' },
  '.cm-lineNumbers .cm-gutterElement': { padding: '0 12px 0 16px' },
  '.cm-foldPlaceholder': {
    backgroundColor: 'var(--bg-raised)',
    border: '1px solid var(--line-2)',
    color: 'var(--ink-2)',
  },
  '.cm-matchingBracket, .cm-nonmatchingBracket': {
    backgroundColor: 'var(--selected)',
    outline: '1px solid var(--line-2)',
  },
  '.cm-searchMatch': { backgroundColor: 'var(--editor-match)' },
  '.cm-searchMatch.cm-searchMatch-selected': { backgroundColor: 'var(--editor-match-selected)' },
  '.cm-selectionMatch': { backgroundColor: 'var(--editor-match)' },
  '.cm-panels': {
    backgroundColor: 'var(--bg-panel)',
    color: 'var(--ink-2)',
    fontFamily: 'var(--font-ui)',
    fontSize: 'var(--text-md)',
  },
  '.cm-panels.cm-panels-bottom': { borderTop: '1px solid var(--line)' },
  '.cm-panel.cm-search': {
    padding: '8px 36px 6px 12px',
    '& input, & button, & label': { margin: '0 6px 4px 0', fontSize: 'inherit' },
    '& label': { display: 'inline-flex', alignItems: 'center', gap: '5px' },
    '& input[type=checkbox]': { margin: '0' },
    '& [name=close]': {
      top: '6px',
      right: '8px',
      width: '24px',
      height: '24px',
      margin: '0',
      borderRadius: 'var(--radius-sm)',
      color: 'var(--ink-3)',
      fontSize: '18px',
      lineHeight: '1',
    },
    '& [name=close]:hover': { backgroundColor: 'var(--hover)', color: 'var(--ink)' },
  },
  '.cm-textfield': {
    height: '26px',
    padding: '0 8px',
    border: '1px solid var(--line-2)',
    borderRadius: 'var(--radius-md)',
    backgroundColor: 'var(--bg-input)',
    color: 'var(--ink)',
  },
  '.cm-button': {
    height: '26px',
    padding: '0 10px',
    border: '1px solid var(--line-2)',
    borderRadius: 'var(--radius-md)',
    backgroundColor: 'var(--bg-raised)',
    backgroundImage: 'none',
    color: 'var(--ink)',
    '&:hover': { borderColor: 'var(--ink-3)' },
    '&:active': { backgroundImage: 'none' },
  },
  '.cm-tooltip': {
    backgroundColor: 'var(--bg-raised)',
    border: '1px solid var(--line-2)',
    borderRadius: 'var(--radius-md)',
  },
  '.cm-tooltip-autocomplete > ul > li[aria-selected]': {
    backgroundColor: 'var(--selected)',
    color: 'var(--ink)',
  },
});

const highlightStyle = HighlightStyle.define([
  {
    tag: [t.keyword, t.controlKeyword, t.operatorKeyword, t.modifier],
    color: 'var(--syntax-keyword)',
  },
  { tag: [t.string, t.special(t.string), t.regexp], color: 'var(--syntax-string)' },
  { tag: [t.number, t.bool, t.null, t.atom], color: 'var(--syntax-number)' },
  {
    tag: [t.comment, t.lineComment, t.blockComment, t.docComment],
    color: 'var(--syntax-comment)',
    fontStyle: 'italic',
  },
  {
    tag: [t.function(t.variableName), t.function(t.propertyName)],
    color: 'var(--syntax-function)',
  },
  {
    tag: [t.definition(t.variableName), t.definition(t.function(t.variableName))],
    color: 'var(--syntax-definition)',
  },
  { tag: [t.className, t.typeName, t.namespace], color: 'var(--syntax-type)' },
  { tag: [t.propertyName, t.attributeName], color: 'var(--syntax-property)' },
  { tag: [t.meta, t.annotation], color: 'var(--syntax-meta)' },
  { tag: [t.self, t.special(t.variableName)], color: 'var(--syntax-keyword)' },
  { tag: [t.operator, t.punctuation, t.bracket], color: 'var(--ink-2)' },
  { tag: t.heading, color: 'var(--syntax-type)', fontWeight: '600' },
  { tag: t.link, color: 'var(--syntax-string)', textDecoration: 'underline' },
  { tag: t.emphasis, fontStyle: 'italic' },
  { tag: t.strong, fontWeight: '600' },
  { tag: t.invalid, color: 'var(--bad)' },
]);

export const editorHighlighting = syntaxHighlighting(highlightStyle);
