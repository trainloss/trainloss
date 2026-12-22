import type { MenuItemConstructorOptions } from 'electron';
import { describe, expect, it } from 'vitest';
import { menuTemplate } from './menu';

function roles(items: MenuItemConstructorOptions[]): string[] {
  return items.flatMap((item) => [
    ...(item.role ? [item.role] : []),
    ...(Array.isArray(item.submenu) ? roles(item.submenu) : []),
  ]);
}

describe('menuTemplate', () => {
  it.each([true, false])('has nothing that reloads or closes the window (mac: %s)', (mac) => {
    const found = roles(menuTemplate(mac, false));
    for (const role of ['reload', 'forceReload', 'close', 'fileMenu', 'viewMenu', 'minimize']) {
      expect(found).not.toContain(role);
    }
  });

  it('keeps zoom and full screen', () => {
    expect(roles(menuTemplate(false, false))).toEqual([
      'resetZoom',
      'zoomIn',
      'zoomOut',
      'togglefullscreen',
    ]);
  });

  it('gives macOS its app, Edit and Window menus', () => {
    expect(roles(menuTemplate(true, false))).toEqual(
      expect.arrayContaining(['appMenu', 'editMenu', 'windowMenu']),
    );
  });

  it('reloads only in development', () => {
    expect(roles(menuTemplate(false, true))).toContain('reload');
  });
});
