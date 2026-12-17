import { BrowserWindow, nativeTheme } from 'electron';
import {
  defaultSettings,
  isSettingKey,
  validateSetting,
  type SettingKey,
  type Settings,
} from '@shared/settings';
import { broadcast } from './broadcast';
import { JsonStore } from './json-store';
import { TITLE_BAR_HEIGHT } from './window';

const store = new JsonStore<Settings>('settings', defaultSettings());

export async function allSettings(): Promise<Settings> {
  const stored = await store.read();
  // Drop unknown or invalid stored values so the renderer only sees valid settings.
  const settings = defaultSettings() as Record<string, unknown>;
  for (const [key, value] of Object.entries(stored)) {
    if (!isSettingKey(key)) continue;
    const valid = validateSetting(key, value);
    if (valid !== null) settings[key] = valid;
  }
  return settings as Settings;
}

export async function getSetting<K extends SettingKey>(key: K): Promise<Settings[K]> {
  return (await allSettings())[key];
}

export async function setSetting(key: string, value: unknown): Promise<Settings> {
  if (!isSettingKey(key)) throw new Error(`Unknown setting: ${key}`);
  const valid = validateSetting(key, value);
  if (valid === null) throw new Error(`Invalid value for ${key}`);
  await store.update((settings) => ({ ...settings, [key]: valid }));
  const settings = await allSettings();
  applySettings(settings);
  broadcast('settings:changed', settings);
  return settings;
}

const OVERLAY_COLORS = {
  dark: { color: '#1e2228', symbolColor: '#b3b8c2' },
  light: { color: '#e6e5e0', symbolColor: '#565c69' },
};

export function applyTitleBarColors(window: BrowserWindow): void {
  if (process.platform === 'darwin' || window.isDestroyed()) return;
  const colors = nativeTheme.shouldUseDarkColors ? OVERLAY_COLORS.dark : OVERLAY_COLORS.light;
  window.setTitleBarOverlay({ ...colors, height: TITLE_BAR_HEIGHT });
}

export function applySettings(settings: Settings): void {
  nativeTheme.themeSource = settings['appearance.theme'];
}

export async function initSettings(): Promise<void> {
  applySettings(await allSettings());
  nativeTheme.on('updated', () => {
    for (const window of BrowserWindow.getAllWindows()) applyTitleBarColors(window);
  });
}
