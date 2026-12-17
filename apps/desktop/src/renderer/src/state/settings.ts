import { create } from 'zustand';
import { defaultSettings, type SettingKey, type Settings } from '@shared/settings';
import { invoke, subscribe } from '../lib/bridge';
import { notifyError } from './notifications';

interface SettingsState {
  values: Settings;
  set<K extends SettingKey>(key: K, value: Settings[K]): void;
}

export const useSettings = create<SettingsState>()(() => ({
  values: defaultSettings(),
  set(key, value) {
    useSettings.setState((state) => ({ values: { ...state.values, [key]: value } }));
    invoke('settings:set', key, value).catch(notifyError);
  },
}));

export function setting<K extends SettingKey>(key: K): Settings[K] {
  return useSettings.getState().values[key];
}

/**
 * The main process sets nativeTheme.themeSource from the Theme setting, which also
 * drives prefers-color-scheme here, so following the media query covers all three choices.
 */
function applyTheme() {
  const dark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset['theme'] = dark ? 'dark' : 'light';
}

function applyEditorSettings(values: Settings) {
  const style = document.documentElement.style;
  style.setProperty('--editor-font-size', `${values['editor.fontSize']}px`);
  style.setProperty('--editor-ligatures', values['editor.ligatures'] ? 'normal' : 'none');
}

export async function initSettings(): Promise<void> {
  applyTheme();
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', applyTheme);
  useSettings.subscribe((state) => applyEditorSettings(state.values));
  subscribe('settings:changed', (values) => useSettings.setState({ values }));
  useSettings.setState({ values: await invoke('settings:all') });
}
