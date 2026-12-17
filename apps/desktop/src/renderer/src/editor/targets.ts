import { MENU_SEPARATOR, type MenuItemSpec } from '@shared/ipc';
import { expandCommand, missingFields, type RunTarget, type TemplateValues } from '@shared/targets';
import { invoke } from '../lib/bridge';
import { basename, relativeTo } from '../lib/paths';
import { useEditors } from '../state/editors';
import { useLayout } from '../state/layout';
import { notifyError } from '../state/notifications';
import { useWorkspace } from '../state/workspace';
import { saveFile } from './actions';

/** Opens the project's targets file, creating it with a starter target if needed. */
export async function editTargets(): Promise<void> {
  const path = await invoke('targets:create');
  useEditors.getState().open({ kind: 'file', path });
}

function projectValues(): Pick<TemplateValues, 'folder' | 'name'> {
  const root = useWorkspace.getState().workspace?.root;
  if (!root) throw new Error('No folder is open');
  return { folder: root, name: basename(root) };
}

/** Types a target's command into the terminal. */
async function runTemplate(
  target: RunTarget,
  kind: 'run' | 'fetch',
  values: Partial<TemplateValues>,
): Promise<void> {
  const template = kind === 'run' ? target.run : target.fetch!;
  const [missing] = missingFields(template, values);
  if (missing) {
    throw new Error(
      `The fetch command of ${target.name} uses {${missing}}, which only run commands have`,
    );
  }
  useLayout.getState().showPanel('terminal');
  const { runInTerminal } = await import('../views/terminal/terminals');
  await runInTerminal(() => expandCommand(template, values));
}

/**
 * Lists the targets in a menu. Choosing one runs the file there, or with `file` left out,
 * runs the target's fetch command.
 */
export async function chooseTarget(file?: string): Promise<void> {
  try {
    const kind = file ? 'run' : 'fetch';
    const result = await invoke('targets:list');
    if (result.error) notifyError(result.error);
    const targets = result.targets.filter((target) => kind === 'run' || target.fetch);
    const items: (MenuItemSpec | typeof MENU_SEPARATOR)[] = targets.map((target, index) => ({
      id: String(index),
      label: target.name,
    }));
    if (targets.length) items.push(MENU_SEPARATOR);
    items.push({ id: 'edit', label: 'Edit targets' });
    const choice = await invoke('menu:context', items);
    if (choice === 'edit') return await editTargets();
    const target = choice === null ? undefined : targets[Number(choice)];
    if (!target) return;
    const values = projectValues();
    if (!file) return await runTemplate(target, 'fetch', values);
    const tab = useEditors
      .getState()
      .tabs.find((candidate) => candidate.input.kind === 'file' && candidate.input.path === file);
    if (tab?.dirty) await saveFile(file);
    await runTemplate(target, 'run', {
      ...values,
      file: relativeTo(values.folder, file).replaceAll('\\', '/'),
    });
  } catch (error) {
    notifyError(error);
  }
}
