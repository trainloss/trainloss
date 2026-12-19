import { create } from 'zustand';
import type { SettingsSection } from '@shared/settings';
import { useEditors } from '../../state/editors';

/** The Settings section on screen, kept here so other views can open one. */
export const useSettingsSection = create<{ section: SettingsSection }>()(() => ({
  section: 'Appearance',
}));

export function openSettings(section?: SettingsSection): void {
  if (section) useSettingsSection.setState({ section });
  useEditors.getState().open({ kind: 'settings' });
}
