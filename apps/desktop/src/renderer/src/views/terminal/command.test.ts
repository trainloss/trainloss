import { describe, expect, it } from 'vitest';
import { pythonCommand, quote, shellKind } from './command';

describe('shellKind', () => {
  it('recognizes Windows shells and treats others as POSIX', () => {
    expect(shellKind('pwsh')).toBe('powershell');
    expect(shellKind('PowerShell')).toBe('powershell');
    expect(shellKind('cmd')).toBe('cmd');
    expect(shellKind('zsh')).toBe('posix');
  });
});

describe('quote', () => {
  it('escapes single quotes for each shell', () => {
    expect(quote("it's", 'powershell')).toBe("'it''s'");
    expect(quote("it's", 'posix')).toBe("'it'\\''s'");
    expect(quote('C:\\a b', 'cmd')).toBe('"C:\\a b"');
  });

  it('keeps dollar signs literal', () => {
    expect(quote('$HOME/x.py', 'posix')).toBe("'$HOME/x.py'");
  });
});

describe('pythonCommand', () => {
  it('calls a quoted interpreter path in PowerShell with the call operator', () => {
    expect(pythonCommand('C:\\w\\train.py', 'powershell', 'C:\\Py\\python.exe')).toBe(
      "& 'C:\\Py\\python.exe' 'C:\\w\\train.py'",
    );
  });

  it('falls back to the python on PATH', () => {
    expect(pythonCommand('/w/train.py', 'bash', null)).toBe("python3 '/w/train.py'");
    expect(pythonCommand('C:\\w\\train.py', 'cmd', null)).toBe('python "C:\\w\\train.py"');
  });
});
