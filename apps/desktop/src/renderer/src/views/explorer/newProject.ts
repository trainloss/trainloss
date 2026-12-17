import { invoke } from '../../lib/bridge';
import { useEditors } from '../../state/editors';
import { notifyError } from '../../state/notifications';

/** Lists the project templates in a menu and creates a project from the chosen one. */
export async function newProject(): Promise<void> {
  try {
    const templates = await invoke('templates:list');
    if (!templates.length) throw new Error('No project templates found');
    const choice = await invoke(
      'menu:context',
      templates.map((template) => ({ id: template.id, label: template.name })),
    );
    if (!choice) return;
    const created = await invoke('templates:create', choice);
    if (created?.open) useEditors.getState().open({ kind: 'file', path: created.open });
  } catch (error) {
    notifyError(error);
  }
}
