import { create } from 'zustand';
import type { SettingsSection } from '@shared/settings';

/** Whether the Settings window is open, and the section it shows. */
export const useSettingsSection = create<{ open: boolean; section: SettingsSection }>()(() => ({
  open: false,
  section: 'Appearance',
}));

/** Opens the Settings window, at a section when one is given. */
export function openSettings(section?: SettingsSection): void {
  useSettingsSection.setState(section ? { open: true, section } : { open: true });
}

export function closeSettings(): void {
  useSettingsSection.setState({ open: false });
}
