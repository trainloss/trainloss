/**
 * Keybindings are written as `Mod+Shift+P`. `Mod` is Command on macOS and Control
 * elsewhere. Chords are not supported.
 */

const isMac = () => window.trainloss.platform === 'darwin';

interface ParsedBinding {
  key: string;
  mod: boolean;
  ctrl: boolean;
  shift: boolean;
  alt: boolean;
}

const KEY_ALIASES: Record<string, string> = {
  esc: 'escape',
  comma: ',',
  backquote: '`',
  space: ' ',
};

export function parseBinding(binding: string): ParsedBinding {
  const parts = binding.split('+').map((part) => part.trim().toLowerCase());
  const key = parts.pop() ?? '';
  return {
    key: KEY_ALIASES[key] ?? key,
    mod: parts.includes('mod'),
    ctrl: parts.includes('ctrl'),
    shift: parts.includes('shift'),
    alt: parts.includes('alt'),
  };
}

export function matchesBinding(event: KeyboardEvent, binding: string): boolean {
  const parsed = parseBinding(binding);
  const mac = isMac();
  const wantMeta = mac && parsed.mod;
  const wantCtrl = parsed.ctrl || (!mac && parsed.mod);
  if (event.metaKey !== wantMeta) return false;
  if (event.ctrlKey !== wantCtrl) return false;
  if (event.shiftKey !== parsed.shift) return false;
  if (event.altKey !== parsed.alt) return false;
  const key = event.key.toLowerCase();
  if (key === parsed.key) return true;
  // Shifted punctuation reports the shifted character, so also compare the physical key.
  return event.code === `Key${parsed.key.toUpperCase()}` || event.code === `Digit${parsed.key}`;
}

/**
 * Whether a shortcut belongs to the shell in the terminal, where Ctrl with a letter edits
 * the command line: Ctrl+W deletes a word there, and must not close an editor. Ctrl+J still
 * closes the panel. On macOS the app's shortcuts use Command, so none of them are in the way.
 */
export function belongsToShell(binding: string): boolean {
  const { key, mod, ctrl, shift, alt } = parseBinding(binding);
  return !isMac() && (mod || ctrl) && !shift && !alt && /^[a-z]$/.test(key) && key !== 'j';
}

const MAC_SYMBOLS: Record<string, string> = {
  mod: '⌘',
  ctrl: '⌃',
  shift: '⇧',
  alt: '⌥',
};

function formatKey(key: string): string {
  if (key === ' ') return 'Space';
  if (key === 'escape') return 'Esc';
  if (key === 'arrowup') return '↑';
  if (key === 'arrowdown') return '↓';
  if (key === 'tab') return 'Tab';
  if (key === 'enter') return 'Enter';
  return key.length === 1 ? key.toUpperCase() : key[0]!.toUpperCase() + key.slice(1);
}

export function formatBinding(binding: string): string {
  const parsed = parseBinding(binding);
  if (isMac()) {
    // Apple orders modifiers as Control, Option, Shift, Command.
    const symbols = [
      parsed.ctrl ? MAC_SYMBOLS['ctrl'] : '',
      parsed.alt ? MAC_SYMBOLS['alt'] : '',
      parsed.shift ? MAC_SYMBOLS['shift'] : '',
      parsed.mod ? MAC_SYMBOLS['mod'] : '',
    ];
    return symbols.join('') + formatKey(parsed.key);
  }
  const names: string[] = [];
  if (parsed.ctrl || parsed.mod) names.push('Ctrl');
  if (parsed.alt) names.push('Alt');
  if (parsed.shift) names.push('Shift');
  return [...names, formatKey(parsed.key)].join('+');
}
