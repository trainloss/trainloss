import { BrowserWindow, dialog } from 'electron';
import { UNSAVED_ANSWER, unsavedQuestion } from '@shared/unsaved';
import { askApp } from './app-bridge';

/**
 * Files with unsaved changes live in the window, which reports their names here. The main
 * process asks about them before it does something that would drop them: closing the
 * window, quitting, or opening another folder.
 */

/** Saving can wait on a question of its own, about a file that changed on disk. */
const SAVE_TIMEOUT_MS = 10 * 60_000;

let names: string[] = [];
/** The user has answered for these files, so closing asks no more. */
let answered = false;
let asking: Promise<boolean> | null = null;

/** Takes the window's list of files with unsaved changes. */
export function setUnsaved(value: unknown): void {
  names = Array.isArray(value) ? value.filter((name) => typeof name === 'string') : [];
  answered = false;
}

async function ask(): Promise<boolean> {
  const options: Electron.MessageBoxOptions = {
    type: 'none',
    noLink: true,
    ...unsavedQuestion(names),
  };
  const [window] = BrowserWindow.getAllWindows();
  const { response } = window
    ? await dialog.showMessageBox(window, options)
    : await dialog.showMessageBox(options);
  if (response === UNSAVED_ANSWER.discard) return true;
  if (response !== UNSAVED_ANSWER.save) return false;
  try {
    await askApp({ name: 'save-files' }, SAVE_TIMEOUT_MS);
    return true;
  } catch {
    // The window has said which file could not be saved.
    return false;
  }
}

/**
 * True when nothing unsaved is in the way: there is nothing, it was saved now, or the
 * user let it go.
 */
export function releaseUnsaved(): Promise<boolean> {
  if (!names.length) return Promise.resolve(true);
  asking ??= ask().finally(() => {
    asking = null;
  });
  return asking;
}

/** Whether the window must ask about unsaved files before it closes. */
export function closingNeedsAnswer(): boolean {
  return names.length > 0 && !answered;
}

/** Asks about unsaved files, and remembers a yes until the files change again. */
export async function answerForClosing(): Promise<boolean> {
  answered = await releaseUnsaved();
  return answered;
}
