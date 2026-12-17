import { describe, expect, it } from 'vitest';
import { basename, dirname, extension, isValidName, joinPath, relativeTo } from './paths';

describe('path helpers', () => {
  it('handles Windows paths', () => {
    expect(basename('C:\\work\\model.py')).toBe('model.py');
    expect(dirname('C:\\work\\model.py')).toBe('C:\\work');
    expect(joinPath('C:\\work', 'a.py')).toBe('C:\\work\\a.py');
  });

  it('handles POSIX paths', () => {
    expect(basename('/home/me/train.py')).toBe('train.py');
    expect(dirname('/home/me/train.py')).toBe('/home/me');
    expect(joinPath('/home/me/', 'a.py')).toBe('/home/me/a.py');
  });

  it('reads extensions in lower case', () => {
    expect(extension('Notebook.IPYNB')).toBe('ipynb');
    expect(extension('.gitignore')).toBe('');
    expect(extension('Makefile')).toBe('');
  });

  it('computes paths relative to a root', () => {
    expect(relativeTo('/work', '/work/src/a.py')).toBe('src/a.py');
    expect(relativeTo('/work', '/other/a.py')).toBe('/other/a.py');
  });

  it('validates entry names', () => {
    expect(isValidName('model.py')).toBe(true);
    expect(isValidName('a/b')).toBe(false);
    expect(isValidName('..')).toBe(false);
    expect(isValidName('  ')).toBe(false);
  });
});
