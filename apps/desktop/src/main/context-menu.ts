import { Menu, type BrowserWindow, type MenuItemConstructorOptions } from 'electron';
import { MENU_SEPARATOR, type MenuItemSpec } from '@shared/ipc';

/** Shows a native context menu and resolves with the chosen item id, or null. */
export function showContextMenu(
  window: BrowserWindow,
  items: (MenuItemSpec | typeof MENU_SEPARATOR)[],
): Promise<string | null> {
  return new Promise((resolve) => {
    const template: MenuItemConstructorOptions[] = items.map((item) =>
      item === MENU_SEPARATOR
        ? { type: 'separator' }
        : {
            label: item.label,
            enabled: item.enabled ?? true,
            ...(item.accelerator ? { accelerator: item.accelerator } : {}),
            click: () => resolve(item.id),
          },
    );
    Menu.buildFromTemplate(template).popup({
      window,
      // On some platforms the click arrives after the menu closes, so wait briefly
      // before reporting that nothing was chosen.
      callback: () => setTimeout(() => resolve(null), 100),
    });
  });
}
