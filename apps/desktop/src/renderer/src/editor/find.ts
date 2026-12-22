import { highlightSelectionMatches } from '@codemirror/search';
import { EditorState } from '@codemirror/state';

/** The find bar's labels, worded and capitalized as in the rest of the app. */
const labels = EditorState.phrases.of({
  next: 'Next',
  previous: 'Previous',
  all: 'Select all',
  'match case': 'Match case',
  regexp: 'Regular expression',
  'by word': 'Whole word',
  replace: 'Replace',
  'replace all': 'Replace all',
  close: 'Close',
});

/** Finding text in an editor. Its keys come from CodeMirror's searchKeymap. */
export const find = [labels, highlightSelectionMatches()];
