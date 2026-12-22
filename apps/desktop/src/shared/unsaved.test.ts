import { describe, expect, it } from 'vitest';
import { UNSAVED_ANSWER, unsavedQuestion } from './unsaved';

describe('unsavedQuestion', () => {
  it('names a single file', () => {
    const question = unsavedQuestion(['train.py']);
    expect(question.message).toBe('Save changes to train.py?');
    expect(question.detail).toBe("Changes you don't save are lost.");
    expect(question.buttons).toEqual(['Save', "Don't save", 'Cancel']);
  });

  it('lists several files, up to a limit', () => {
    const names = Array.from({ length: 12 }, (_, index) => `file-${index + 1}.py`);
    const question = unsavedQuestion(names);
    expect(question.message).toBe('Save changes to 12 files?');
    expect(question.detail).toContain('file-10.py\nand 2 more');
    expect(question.detail).not.toContain('file-11.py');
    expect(question.buttons[UNSAVED_ANSWER.save]).toBe('Save all');
  });

  it('cancels when the dialog is dismissed', () => {
    expect(unsavedQuestion(['a']).cancelId).toBe(UNSAVED_ANSWER.cancel);
  });
});
