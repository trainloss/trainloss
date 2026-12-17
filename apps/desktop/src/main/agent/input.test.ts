import { describe, expect, it } from 'vitest';
import { invalidInput, replaceOnce } from './input';
import type { ToolDefinition } from './types';

const tool: ToolDefinition = {
  name: 'read_file',
  description: '',
  schema: {
    type: 'object',
    properties: {
      path: { type: 'string', description: '' },
      start_line: { type: 'integer', description: '' },
    },
    required: ['path'],
    additionalProperties: false,
  },
};

describe('invalidInput', () => {
  it('accepts input that matches the schema', () => {
    expect(invalidInput(tool, { path: 'a.py' })).toBeNull();
    expect(invalidInput(tool, { path: 'a.py', start_line: 4 })).toBeNull();
  });

  it('reports missing, unknown and mistyped fields', () => {
    expect(invalidInput(tool, {})).toBe('Missing path');
    expect(invalidInput(tool, { path: 'a', extra: 1 })).toBe('Unknown field extra');
    expect(invalidInput(tool, { path: 3 })).toBe('path must be a string');
    expect(invalidInput(tool, { path: 'a', start_line: 1.5 })).toBe(
      'start_line must be an integer',
    );
    expect(invalidInput(tool, ['a'])).toBe('Input must be an object');
  });
});

describe('replaceOnce', () => {
  it('replaces a single occurrence', () => {
    expect(replaceOnce('a = 1\nb = 2\n', 'b = 2', 'b = 3')).toBe('a = 1\nb = 3\n');
  });

  it('rejects text that is missing or repeated', () => {
    expect(() => replaceOnce('x', 'y', 'z')).toThrow('not found');
    expect(() => replaceOnce('x x', 'x', 'z')).toThrow('more than once');
    expect(() => replaceOnce('x', '', 'z')).toThrow('empty');
  });
});
