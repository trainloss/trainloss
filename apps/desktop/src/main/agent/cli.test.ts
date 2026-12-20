import { win32 } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { lineReader, readShim, tail } from './cli';

vi.mock('../login-path', () => ({ loadLoginPath: async () => undefined }));

describe('readShim', () => {
  const folder = 'C:\\npm';

  it('runs the script an npm shim points at with node', () => {
    const text = [
      '@ECHO off',
      'IF EXIST "%dp0%\\node.exe" (',
      '  SET "_prog=%dp0%\\node.exe"',
      ')',
      'endLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & "%_prog%"  "%dp0%\\node_modules\\@openai\\codex\\bin\\codex.js" %*',
    ].join('\r\n');
    const program = readShim(win32.join(folder, 'codex.cmd'), text)!;
    expect(program.args).toEqual([
      win32.join(folder, 'node_modules', '@openai', 'codex', 'bin', 'codex.js'),
    ]);
    expect(program.command.toLowerCase()).toContain('node');
  });

  it('runs a native program directly', () => {
    const text = '"%dp0%\\node_modules\\@anthropic-ai\\claude-code\\bin\\claude.exe"   %*';
    expect(readShim(win32.join(folder, 'claude.cmd'), text)).toEqual({
      command: win32.join(
        folder,
        'node_modules',
        '@anthropic-ai',
        'claude-code',
        'bin',
        'claude.exe',
      ),
      args: [],
      path: win32.join(folder, 'claude.cmd'),
    });
  });

  it('gives up on files it cannot read', () => {
    expect(readShim(win32.join(folder, 'x.cmd'), '@echo hello')).toBeNull();
  });
});

describe('lineReader and tail', () => {
  it('hands over complete lines across chunks', () => {
    const lines: string[] = [];
    const read = lineReader((line) => lines.push(line));
    read('{"a":');
    read('1}\n{"b"');
    read(':2}\n\n');
    expect(lines).toEqual(['{"a":1}', '{"b":2}']);
  });

  it('keeps the last two meaningful lines of error output', () => {
    expect(tail('one\ntwo\n\nthree\n')).toBe('two three');
  });
});
