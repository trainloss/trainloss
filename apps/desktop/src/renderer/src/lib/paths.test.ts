import { describe, expect, it } from 'vitest';
import {
  basename,
  dirname,
  extension,
  isValidName,
  isWithin,
  joinPath,
  movedPath,
  relativeTo,
} from './paths';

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
    expect(relativeTo('/work', '/workspace/a.py')).toBe('/workspace/a.py');
  });

  it('tells what is inside a folder', () => {
    expect(isWithin('C:\\work', 'C:\\work')).toBe(true);
    expect(isWithin('C:\\work', 'C:\\work\\src\\a.py')).toBe(true);
    expect(isWithin('C:\\work', 'C:\\work-2\\a.py')).toBe(false);
    expect(isWithin('C:\\', 'C:\\work')).toBe(true);
    expect(isWithin('/work', '/')).toBe(false);
  });

  it('follows a renamed file or folder', () => {
    expect(movedPath('/work/a.py', '/work/a.py', '/work/b.py')).toBe('/work/b.py');
    expect(movedPath('/work/old/x/a.py', '/work/old', '/work/new')).toBe('/work/new/x/a.py');
    expect(movedPath('/work/older/a.py', '/work/old', '/work/new')).toBe('/work/older/a.py');
  });

  it('validates entry names', () => {
    expect(isValidName('model.py')).toBe(true);
    expect(isValidName('a/b')).toBe(false);
    expect(isValidName('..')).toBe(false);
    expect(isValidName('  ')).toBe(false);
  });
});
