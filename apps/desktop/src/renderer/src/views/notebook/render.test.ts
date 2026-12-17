import { describe, expect, it } from 'vitest';
import { isEmptyHtml, pickMime } from './render';

describe('pickMime', () => {
  it('prefers rich formats to plain text', () => {
    expect(pickMime({ 'text/plain': 'x', 'text/html': '<b>x</b>' })).toBe('text/html');
    expect(pickMime({ 'text/plain': '<Figure>', 'image/png': 'iVBOR' })).toBe('image/png');
  });

  it('skips formats it is asked to skip and ones it cannot show', () => {
    const data = { 'text/plain': 'x', 'text/html': '<script></script>' };
    expect(pickMime(data, new Set(['text/html']))).toBe('text/plain');
    expect(pickMime({ 'application/vnd.jupyter.widget-view+json': {} })).toBeNull();
  });

  it('accepts JSON objects', () => {
    expect(pickMime({ 'application/json': { a: 1 } })).toBe('application/json');
  });
});

describe('isEmptyHtml', () => {
  it('treats markup without text or media as empty', () => {
    expect(isEmptyHtml('<div>\n</div>')).toBe(true);
    expect(isEmptyHtml('<div>1</div>')).toBe(false);
    expect(isEmptyHtml('<img src="data:,">')).toBe(false);
  });
});
