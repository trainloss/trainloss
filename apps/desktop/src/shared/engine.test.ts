import { describe, expect, it } from 'vitest';
import { isAllowedEngineMethod, isInstallablePackage } from './engine';

describe('engine allowlists', () => {
  it('allows methods in known namespaces only', () => {
    expect(isAllowedEngineMethod('system.info')).toBe(true);
    expect(isAllowedEngineMethod('weights.stats')).toBe(true);
    expect(isAllowedEngineMethod('system')).toBe(false);
    expect(isAllowedEngineMethod('os.system')).toBe(false);
    expect(isAllowedEngineMethod('test.add')).toBe(false);
  });

  it('installs packages from the fixed list only', () => {
    expect(isInstallablePackage('torch')).toBe(true);
    expect(isInstallablePackage('--index-url=https://example.com')).toBe(false);
  });
});
