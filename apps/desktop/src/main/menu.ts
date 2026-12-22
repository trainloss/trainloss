import type { MenuItemConstructorOptions } from 'electron';

/**
 * The application menu. macOS shows it, and its Edit items are what make the clipboard
 * keys work there. Elsewhere it is never drawn and only its shortcuts count.
 *
 * Electron's own default menu is not used. Its Reload drops the page with everything
 * unsaved in it, its Close takes Ctrl+W from the tabs, and both take keys that shells in
 * the terminal use.
 */
export function menuTemplate(mac: boolean, dev: boolean): MenuItemConstructorOptions[] {
  const view: MenuItemConstructorOptions = {
    label: 'View',
    submenu: [
      { role: 'resetZoom' },
      { role: 'zoomIn' },
      { role: 'zoomOut' },
      { type: 'separator' },
      { role: 'togglefullscreen' },
      ...(dev
        ? ([
            { type: 'separator' },
            { role: 'reload' },
            { role: 'toggleDevTools' },
          ] satisfies MenuItemConstructorOptions[])
        : []),
    ],
  };
  return mac ? [{ role: 'appMenu' }, { role: 'editMenu' }, view, { role: 'windowMenu' }] : [view];
}
