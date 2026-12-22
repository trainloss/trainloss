import type { MessageBoxSpec } from './ipc';

/** The answers to `unsavedQuestion`, by the index of their button. */
export const UNSAVED_ANSWER = { save: 0, discard: 1, cancel: 2 } as const;

/** Names listed in the question; a longer list ends with how many more there are. */
const MAX_LISTED = 10;

/** Asks what to do with files that have unsaved changes, before they close. */
export function unsavedQuestion(names: readonly string[]): MessageBoxSpec {
  const one = names.length === 1;
  const listed = names.slice(0, MAX_LISTED);
  if (names.length > MAX_LISTED) listed.push(`and ${names.length - MAX_LISTED} more`);
  return {
    message: one ? `Save changes to ${names[0]}?` : `Save changes to ${names.length} files?`,
    detail: `${one ? '' : `${listed.join('\n')}\n\n`}Changes you don't save are lost.`,
    buttons: [one ? 'Save' : 'Save all', "Don't save", 'Cancel'],
    defaultId: UNSAVED_ANSWER.save,
    cancelId: UNSAVED_ANSWER.cancel,
  };
}
