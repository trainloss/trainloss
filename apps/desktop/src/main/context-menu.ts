import { Menu, type BrowserWindow, type MenuItemConstructorOptions } from 'electron';
import { MENU_SEPARATOR, type MenuItemSpec } from '@shared/ipc';

/** Shows a native context menu and resolves with the chosen item id, or null. */
export function showContextMenu(
  window: BrowserWindow,
  items: (MenuItemSpec | typeof MENU_SEPARATOR)[],
): Promise<string | null> {
  return new Promise((resolve) => {
    const build = (
      entries: (MenuItemSpec | typeof MENU_SEPARATOR)[],
    ): MenuItemConstructorOptions[] =>
      entries.map((item) => {
        if (item === MENU_SEPARATOR) return { type: 'separator' };
        if (item.submenu) {
          return { label: item.label, enabled: item.enabled ?? true, submenu: build(item.submenu) };
        }
        return {
          label: item.label,
          enabled: item.enabled ?? true,
          ...(item.checked !== undefined
            ? { type: 'checkbox' as const, checked: item.checked }
            : {}),
          ...(item.accelerator ? { accelerator: item.accelerator } : {}),
          click: () => resolve(item.id),
        };
      });
    Menu.buildFromTemplate(build(items)).popup({
      window,
      // On some platforms the click arrives after the menu closes, so wait briefly
      // before reporting that nothing was chosen.
      callback: () => setTimeout(() => resolve(null), 100),
    });
  });
}
