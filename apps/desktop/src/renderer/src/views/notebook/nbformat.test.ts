import { describe, expect, it } from 'vitest';
import {
  appendOutput,
  applyCarriageReturns,
  newCell,
  parseNotebook,
  serializeNotebook,
  splitLines,
  type Output,
} from './nbformat';
// Written by nbformat 5 with nbformat.write.
import sample from './fixtures/sample.ipynb?raw';

describe('parseNotebook', () => {
  it('joins multiline strings', () => {
    const notebook = parseNotebook(sample);
    expect(notebook.cells.map((cell) => cell.type)).toEqual([
      'markdown',
      'code',
      'code',
      'code',
      'code',
      'raw',
    ]);
    expect(notebook.cells[0]?.source).toBe('# Loss curve\n\nTokens per step: 2¹⁹');
    expect(notebook.cells[1]?.outputs[0]).toEqual({
      output_type: 'stream',
      name: 'stdout',
      text: 'step 1\n',
    });
    const frame = notebook.cells[2]?.outputs[0];
    expect(frame?.output_type === 'execute_result' && frame.data['text/html']).toBe(
      '<table>\n<tr><td>1</td></tr>\n</table>',
    );
    expect(notebook.cells[4]?.executionCount).toBeNull();
  });

  it('treats an empty file as a new notebook', () => {
    const notebook = parseNotebook('');
    expect(notebook.cells).toHaveLength(1);
    expect(notebook.cells[0]?.id).toMatch(/^[0-9a-f]{8}$/);
    expect(notebook.nbformatMinor).toBe(5);
  });

  it('rejects other formats', () => {
    expect(() => parseNotebook('{"nbformat": 3, "worksheets": []}')).toThrow('format 3');
    expect(() => parseNotebook('{')).toThrow('not valid JSON');
  });
});

describe('serializeNotebook', () => {
  it('writes an unchanged notebook byte for byte', () => {
    expect(serializeNotebook(parseNotebook(sample))).toBe(sample);
  });

  it('gives new cells ids only from format 4.5', () => {
    expect(newCell('code', 5).id).toMatch(/^[0-9a-f]{8}$/);
    expect(newCell('code', 4).id).toBeUndefined();
    const old = parseNotebook(
      '{"cells": [{"cell_type": "markdown", "metadata": {}, "source": "a"}], "metadata": {}, "nbformat": 4, "nbformat_minor": 2}',
    );
    expect(serializeNotebook(old)).not.toContain('"id"');
  });

  it('keeps fields it does not edit', () => {
    const text =
      '{"cells": [{"attachments": {"a.png": {"image/png": "x"}}, "cell_type": "markdown", "metadata": {"tags": ["t"]}, "source": "![a](attachment:a.png)"}], "metadata": {"custom": 1}, "nbformat": 4, "nbformat_minor": 4}';
    const saved = JSON.parse(serializeNotebook(parseNotebook(text)));
    expect(saved.cells[0].attachments).toEqual({ 'a.png': { 'image/png': 'x' } });
    expect(saved.cells[0].metadata).toEqual({ tags: ['t'] });
    expect(saved.metadata).toEqual({ custom: 1 });
  });
});

describe('splitLines', () => {
  it('keeps line endings', () => {
    expect(splitLines('a\nb\r\n\nc')).toEqual(['a\n', 'b\r\n', '\n', 'c']);
    expect(splitLines('')).toEqual([]);
  });
});

describe('stream outputs', () => {
  const stdout = (text: string): Output => ({ output_type: 'stream', name: 'stdout', text });

  it('replaces a line after a carriage return', () => {
    expect(applyCarriageReturns('10%\r50%\r100%\ndone')).toBe('100%\ndone');
    expect(applyCarriageReturns('a\r\nb')).toBe('a\nb');
    expect(applyCarriageReturns('10%\r')).toBe('10%\r');
  });

  it('joins text on the same stream and keeps progress on one line', () => {
    let outputs = appendOutput([], stdout('10%\r'));
    outputs = appendOutput(outputs, stdout('50%\r'));
    outputs = appendOutput(outputs, stdout('100%\n'));
    expect(outputs).toEqual([stdout('100%\n')]);
    outputs = appendOutput(outputs, { output_type: 'stream', name: 'stderr', text: 'warn\n' });
    expect(outputs).toHaveLength(2);
  });
});
