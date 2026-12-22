import { afterEach, describe, expect, it, vi } from 'vitest';
import { belongsToShell } from './keybindings';

const on = (platform: string) => vi.stubGlobal('window', { trainloss: { platform } });

describe('belongsToShell', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('leaves Ctrl with a letter to the shell', () => {
    on('win32');
    expect(['Mod+W', 'Mod+S', 'Mod+B', 'Mod+O'].map(belongsToShell)).toEqual([
      true,
      true,
      true,
      true,
    ]);
  });

  it('keeps shortcuts that a shell has no use for', () => {
    on('linux');
    for (const binding of ['Mod+J', 'Mod+Shift+P', 'Ctrl+`', 'Ctrl+Tab', 'Mod+,']) {
      expect(belongsToShell(binding)).toBe(false);
    }
  });

  it('keeps every shortcut on macOS, where they use Command', () => {
    on('darwin');
    expect(belongsToShell('Mod+W')).toBe(false);
  });
});
