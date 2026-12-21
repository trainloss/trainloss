/**
 * Every user setting is declared here. The main process validates writes against this
 * schema and the Settings editor renders its form from it.
 */

interface BaseSetting<T> {
  section: SettingsSection;
  label: string;
  default: T;
}

export interface BooleanSetting extends BaseSetting<boolean> {
  type: 'boolean';
}

export interface NumberSetting extends BaseSetting<number> {
  type: 'number';
  min: number;
  max: number;
  step?: number;
  unit?: string;
}

export interface StringSetting extends BaseSetting<string> {
  type: 'string';
  /** Shows a file picker next to the field. */
  browse?: 'file' | 'directory';
}

export interface EnumSetting<V extends string = string> extends BaseSetting<V> {
  type: 'enum';
  options: readonly { value: V; label: string }[];
}

export type SettingSpec = BooleanSetting | NumberSetting | StringSetting | EnumSetting;

// In the usual order of an IDE's settings: how it looks, editing, the built-in tools,
// the language, then the agent and the accounts it signs in with.
export const SETTINGS_SECTIONS = [
  'Appearance',
  'Editor',
  'Terminal',
  'Git',
  'Python',
  'Agent',
  'Connections',
] as const;
export type SettingsSection = (typeof SETTINGS_SECTIONS)[number];

export const SETTINGS = {
  'appearance.theme': {
    section: 'Appearance',
    type: 'enum',
    label: 'Theme',
    default: 'system',
    options: [
      { value: 'system', label: 'System' },
      { value: 'dark', label: 'Dark' },
      { value: 'light', label: 'Light' },
    ],
  },
  'editor.fontSize': {
    section: 'Editor',
    type: 'number',
    label: 'Font size',
    default: 13,
    min: 9,
    max: 28,
    unit: 'px',
  },
  'editor.ligatures': {
    section: 'Editor',
    type: 'boolean',
    label: 'Font ligatures',
    default: false,
  },
  'editor.wordWrap': {
    section: 'Editor',
    type: 'boolean',
    label: 'Wrap long lines',
    default: false,
  },
  'python.interpreter': {
    section: 'Python',
    type: 'string',
    label: 'Interpreter path',
    default: '',
    browse: 'file',
  },
  'python.engineIdleMinutes': {
    section: 'Python',
    type: 'number',
    label: 'Stop the engine after idle time',
    default: 10,
    min: 1,
    max: 240,
    unit: 'min',
  },
  'terminal.shell': {
    section: 'Terminal',
    type: 'string',
    label: 'Shell path',
    default: '',
    browse: 'file',
  },
  'agent.conversations': {
    section: 'Agent',
    type: 'enum',
    label: 'Auto conversations',
    default: 'auto',
    options: [
      { value: 'auto', label: 'Auto: start a new conversation with a handoff as context fills' },
      { value: 'ask', label: 'Ask: let me choose when the context limit is reached' },
      { value: 'off', label: 'Off: I manage conversations myself' },
    ],
  },
  'agent.askThreshold': {
    section: 'Agent',
    type: 'number',
    label: 'Context limit for Ask',
    default: 45,
    min: 5,
    max: 95,
    unit: '% of the context window',
  },
  'agent.effort': {
    section: 'Agent',
    type: 'enum',
    label: 'Effort, for models that take one',
    default: 'high',
    options: [
      { value: 'low', label: 'Low' },
      { value: 'medium', label: 'Medium' },
      { value: 'high', label: 'High' },
      { value: 'xhigh', label: 'Extra high' },
      { value: 'max', label: 'Max' },
    ],
  },
  'git.pullUncommitted': {
    section: 'Git',
    type: 'enum',
    label: 'Uncommitted changes when pulling',
    default: 'ask',
    options: [
      { value: 'ask', label: 'Ask each time' },
      { value: 'stash', label: 'Put them aside and bring them back' },
      { value: 'commit', label: 'Commit them first' },
    ],
  },
} as const satisfies Record<string, SettingSpec>;

export type SettingKey = keyof typeof SETTINGS;

type ValueOf<S> = S extends { type: 'boolean' }
  ? boolean
  : S extends { type: 'number' }
    ? number
    : S extends { options: readonly { value: infer V }[] }
      ? V
      : string;

export type Settings = { [K in SettingKey]: ValueOf<(typeof SETTINGS)[K]> };

export function defaultSettings(): Settings {
  const values: Record<string, unknown> = {};
  for (const [key, spec] of Object.entries(SETTINGS)) values[key] = spec.default;
  return values as Settings;
}

export function isSettingKey(key: string): key is SettingKey {
  return Object.prototype.hasOwnProperty.call(SETTINGS, key);
}

/** Returns the value coerced to the setting's type, or null when it is not valid. */
export function validateSetting(key: SettingKey, value: unknown): unknown {
  const spec: SettingSpec = SETTINGS[key];
  switch (spec.type) {
    case 'boolean':
      return typeof value === 'boolean' ? value : null;
    case 'number': {
      if (typeof value !== 'number' || !Number.isFinite(value)) return null;
      return Math.min(spec.max, Math.max(spec.min, value));
    }
    case 'string':
      return typeof value === 'string' ? value : null;
    case 'enum':
      return spec.options.some((option) => option.value === value) ? value : null;
  }
}

/** Secrets with a fixed name, whose status the Settings editor shows. */
export const SECRET_KEYS = ['huggingface.token'] as const;
export type NamedSecret = (typeof SECRET_KEYS)[number];

/**
 * Secrets are stored encrypted by the main process and never sent to the renderer. Each
 * connection keeps its key under its own name; `agent.apiKey.*` are keys from before
 * connections, read once to move them into connections.
 */
export type SecretKey = NamedSecret | `connection.${string}` | `agent.apiKey.${string}`;

export function isSecretKey(key: string): key is SecretKey {
  return (
    (SECRET_KEYS as readonly string[]).includes(key) ||
    /^connection\.[A-Za-z0-9_-]+$/.test(key) ||
    /^agent\.apiKey\.[a-z-]+$/.test(key)
  );
}
