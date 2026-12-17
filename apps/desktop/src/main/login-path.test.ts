import { describe, expect, it } from 'vitest';
import { loginShellPath, mergePaths, pathFromEnvOutput } from './login-path';

describe('pathFromEnvOutput', () => {
  it('reads PATH between the markers and ignores profile output around them', () => {
    const output = [
      'Welcome back',
      '_TRAINLOSS_ENV_HOME=/Users/user',
      'PATH=/opt/homebrew/bin:/usr/bin:/bin',
      'SHELL=/bin/zsh',
      '_TRAINLOSS_ENV_',
      'PATH=/wrong',
    ].join('\n');
    expect(pathFromEnvOutput(output)).toBe('/opt/homebrew/bin:/usr/bin:/bin');
  });

  it('returns null without both markers or without PATH', () => {
    expect(pathFromEnvOutput('PATH=/usr/bin')).toBeNull();
    expect(pathFromEnvOutput('_TRAINLOSS_ENV_HOME=/root\n_TRAINLOSS_ENV_')).toBeNull();
  });
});

describe('mergePaths', () => {
  it('puts the login folders first and keeps the rest once', () => {
    expect(mergePaths('/opt/homebrew/bin:/usr/bin:/bin', '/usr/bin:/bin:/usr/sbin:/sbin')).toBe(
      '/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin',
    );
    expect(mergePaths('/usr/bin', undefined)).toBe('/usr/bin');
  });
});

describe.skipIf(process.platform === 'win32')('loginShellPath', () => {
  it('reads PATH from a login shell', async () => {
    const path = await loginShellPath('/bin/sh');
    expect(path?.split(':')).toContain('/usr/bin');
  });

  it('returns null when the shell cannot start', async () => {
    expect(await loginShellPath('/no/such/shell')).toBeNull();
  });
});
