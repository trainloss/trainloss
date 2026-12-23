import { formatBinding } from '../commands/keybindings';
import { getCommand } from '../commands/registry';
import styles from './Shortcuts.module.css';

const SHORTCUTS = [
  'workbench.showCommands',
  'search.open',
  'workbench.openSettings',
  'workbench.toggleAgent',
];

/** Shown in the editor area when no editor is open. */
export function Shortcuts() {
  return (
    <dl className={styles.list}>
      {SHORTCUTS.map((id) => {
        const command = getCommand(id);
        if (!command?.keybinding) return null;
        return (
          <div key={id} className={styles.row}>
            <dt>{command.title}</dt>
            <dd>
              <kbd className={styles.kbd}>{formatBinding(command.keybinding)}</kbd>
            </dd>
          </div>
        );
      })}
    </dl>
  );
}
