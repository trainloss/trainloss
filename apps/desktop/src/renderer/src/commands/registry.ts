import { modalOpen } from '../ui/modal';
import { belongsToShell, matchesBinding } from './keybindings';

export interface Command {
  id: string;
  title: string;
  category?: string;
  keybinding?: string;
  /** Hidden commands run from keybindings but are not listed in the palette. */
  hidden?: boolean;
  enabled?: () => boolean;
  run: () => unknown;
}

const commands = new Map<string, Command>();

export function registerCommand(command: Command): () => void {
  commands.set(command.id, command);
  return () => {
    if (commands.get(command.id) === command) commands.delete(command.id);
  };
}

export function registerCommands(list: Command[]): () => void {
  const disposers = list.map(registerCommand);
  return () => disposers.forEach((dispose) => dispose());
}

export function getCommand(id: string): Command | undefined {
  return commands.get(id);
}

export function listCommands(): Command[] {
  return [...commands.values()]
    .filter((command) => !command.hidden && (command.enabled?.() ?? true))
    .sort((a, b) => commandLabel(a).localeCompare(commandLabel(b)));
}

export function commandLabel(command: Command): string {
  return command.category ? `${command.category}: ${command.title}` : command.title;
}

export async function executeCommand(id: string): Promise<void> {
  const command = commands.get(id);
  if (!command || command.enabled?.() === false) return;
  await command.run();
}

/** Runs the first command whose keybinding matches. Returns true when one ran. */
export function dispatchKeyboardEvent(event: KeyboardEvent): boolean {
  if (modalOpen()) return false;
  const inTerminal = event.target instanceof Element && event.target.closest('.xterm') !== null;
  for (const command of commands.values()) {
    if (!command.keybinding || !matchesBinding(event, command.keybinding)) continue;
    if (inTerminal && belongsToShell(command.keybinding)) continue;
    if (command.enabled?.() === false) continue;
    event.preventDefault();
    event.stopPropagation();
    void command.run();
    return true;
  }
  return false;
}
