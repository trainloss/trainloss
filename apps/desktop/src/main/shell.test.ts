import { describe, expect, it } from 'vitest';
import { commandInvocation, pythonFolders, shellCommand, virtualEnvRoot } from './shell';

describe('shellCommand', () => {
  it('uses the configured shell as given', () => {
    expect(shellCommand('/usr/bin/fish', 'linux', {})).toEqual({ file: '/usr/bin/fish', args: [] });
  });

  it('falls back to each platform default', () => {
    expect(shellCommand('', 'win32', {})).toEqual({ file: 'powershell.exe', args: ['-NoLogo'] });
    expect(shellCommand('', 'darwin', {})).toEqual({ file: '/bin/zsh', args: ['-l'] });
    expect(shellCommand('', 'linux', { SHELL: '/bin/zsh' })).toEqual({
      file: '/bin/zsh',
      args: [],
    });
    expect(shellCommand('', 'linux', {})).toEqual({ file: '/bin/bash', args: [] });
  });
});

describe('pythonFolders', () => {
  it('adds a Windows installation and its Scripts folder', () => {
    const folders = pythonFolders('C:/Python313/python.exe', 'win32', () => true);
    expect(folders.map((folder) => folder.replaceAll('\\', '/'))).toEqual([
      'C:/Python313',
      'C:/Python313/Scripts',
    ]);
  });

  it('adds only the folder of a virtual environment interpreter', () => {
    expect(pythonFolders('/work/.venv/bin/python', 'linux', () => false)).toEqual([
      '/work/.venv/bin',
    ]);
  });
});

describe('virtualEnvRoot', () => {
  it('finds the environment from its pyvenv.cfg', () => {
    const root = virtualEnvRoot('/work/.venv/bin/python', (path) =>
      path.replaceAll('\\', '/').endsWith('/work/.venv/pyvenv.cfg'),
    );
    expect(root?.replaceAll('\\', '/')).toBe('/work/.venv');
    expect(virtualEnvRoot('/usr/bin/python3', () => false)).toBeNull();
  });
});

describe('commandInvocation', () => {
  it('runs PowerShell without a profile or prompts', () => {
    expect(
      commandInvocation({ file: 'powershell.exe', args: ['-NoLogo'] }, 'pip list', 'win32'),
    ).toEqual({
      file: 'powershell.exe',
      args: ['-NoLogo', '-NoProfile', '-NonInteractive', '-Command', 'pip list'],
    });
  });

  it('passes cmd command lines through as one string', () => {
    expect(
      commandInvocation({ file: 'C:/Windows/System32/cmd.exe', args: [] }, 'dir', 'win32'),
    ).toEqual({
      cmd: 'C:/Windows/System32/cmd.exe',
      line: 'dir',
    });
  });

  it('uses a login shell on macOS only', () => {
    expect(commandInvocation({ file: '/bin/zsh', args: ['-l'] }, 'ls', 'darwin')).toEqual({
      file: '/bin/zsh',
      args: ['-lc', 'ls'],
    });
    expect(commandInvocation({ file: '/bin/bash', args: [] }, 'ls', 'linux')).toEqual({
      file: '/bin/bash',
      args: ['-c', 'ls'],
    });
  });
});
