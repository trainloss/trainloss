import { describe, expect, it } from 'vitest';
import { messagePreface, readContext } from './preface';

describe('the message preface', () => {
  it('is empty when there is nothing to point at', () => {
    expect(messagePreface({ activeFile: null })).toBe('');
    expect(messagePreface({ activeFile: null, references: [] })).toBe('');
  });

  it('names the open file and each attached paper the way read_paper takes it', () => {
    expect(
      messagePreface({
        activeFile: 'train.py',
        references: [
          {
            kind: 'paper',
            ref: { kind: 'builtin', id: 'vaswani-2017' },
            title: 'Attention Is All You Need',
          },
          {
            kind: 'paper',
            ref: { kind: 'custom', model: 'small-lm', id: 'smith-2026' },
            title: 'A Small Model',
          },
          { kind: 'pdf', path: 'C:/work/notes.pdf', title: 'notes.pdf' },
        ],
      }),
    ).toBe(
      [
        'Open file: train.py',
        'Papers the user refers to (read them with read_paper):',
        '- Attention Is All You Need (paper: vaswani-2017)',
        '- A Small Model (paper: custom:small-lm/smith-2026)',
        '- notes.pdf (PDF: C:/work/notes.pdf)',
        '',
        '',
      ].join('\n'),
    );
  });

  it('keeps the references the window sends only when they are well formed', () => {
    expect(
      readContext({
        activeFile: 'train.py',
        references: [
          { kind: 'paper', ref: { kind: 'builtin', id: 'vaswani-2017' }, title: ' Attention ' },
          { kind: 'paper', ref: { kind: 'builtin', id: '../secret' }, title: 'Bad id' },
          { kind: 'paper', ref: { kind: 'builtin', id: 'lecun-1998' }, title: '' },
          { kind: 'pdf', path: 'C:/work/notes.pdf', title: 'notes.pdf' },
          { kind: 'pdf', path: 'C:/work/run.sh', title: 'Not a PDF' },
          'junk',
        ],
      }),
    ).toEqual({
      activeFile: 'train.py',
      references: [
        { kind: 'paper', ref: { kind: 'builtin', id: 'vaswani-2017' }, title: 'Attention' },
        { kind: 'pdf', path: 'C:/work/notes.pdf', title: 'notes.pdf' },
      ],
    });
    expect(readContext(null)).toEqual({ activeFile: null, references: [] });
    expect(readContext({ activeFile: 7, references: 'x' })).toEqual({
      activeFile: null,
      references: [],
    });
  });
});
