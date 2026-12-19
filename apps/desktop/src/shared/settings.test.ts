import { describe, expect, it } from 'vitest';
import { defaultSettings, isSecretKey, isSettingKey, validateSetting } from './settings';

describe('settings schema', () => {
  it('provides a default for every setting', () => {
    const defaults = defaultSettings();
    expect(defaults['appearance.theme']).toBe('system');
    expect(defaults['editor.fontSize']).toBe(13);
  });

  it('recognizes keys', () => {
    expect(isSettingKey('editor.fontSize')).toBe(true);
    expect(isSettingKey('editor.unknown')).toBe(false);
    expect(isSecretKey('agent.apiKey.openai')).toBe(true);
    expect(isSecretKey('connection.c-1a2b')).toBe(true);
    expect(isSecretKey('connection.../x')).toBe(false);
    expect(isSecretKey('editor.fontSize')).toBe(false);
  });

  it('clamps numbers to their range', () => {
    expect(validateSetting('editor.fontSize', 100)).toBe(28);
    expect(validateSetting('editor.fontSize', 2)).toBe(9);
    expect(validateSetting('editor.fontSize', Number.NaN)).toBeNull();
  });

  it('rejects values of the wrong type', () => {
    expect(validateSetting('editor.ligatures', 'yes')).toBeNull();
    expect(validateSetting('appearance.theme', 'purple')).toBeNull();
    expect(validateSetting('appearance.theme', 'light')).toBe('light');
  });
});
