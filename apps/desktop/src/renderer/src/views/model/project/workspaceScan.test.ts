import { describe, expect, it } from 'vitest';
import { clashes, freeName, joinPath, type WorkspaceScan } from './workspaceScan';

function scanOf(paths: string[]): WorkspaceScan {
  const names = new Set(paths.filter((path) => !path.includes('/')));
  return {
    names,
    existing: new Set(paths),
    python: names.has('pyproject.toml'),
    src: names.has('src'),
    empty: paths.length === 0,
  };
}

const file = (path: string) => ({ path, text: '' });

describe('placing a project in the open folder', () => {
  it('picks the first free folder name', () => {
    expect(freeName('lenet-5', new Set())).toBe('lenet-5');
    expect(freeName('lenet-5', new Set(['lenet-5', 'lenet-5-2']))).toBe('lenet-5-3');
  });

  it('joins paths with the folder’s own separator', () => {
    expect(joinPath('C:\\work\\', 'src/lenet5/model.py')).toBe('C:\\work\\src\\lenet5\\model.py');
    expect(joinPath('/home/me/work', 'README.md')).toBe('/home/me/work/README.md');
  });

  it('finds a package, test or weights file that is already there', () => {
    const scan = scanOf([
      'pyproject.toml',
      'src',
      'src/lenet5',
      'tests',
      'tests/test_other.py',
      'weights',
      'weights/lenet5.safetensors',
    ]);
    const files = [
      file('src/lenet5/model.py'),
      file('src/lenet5/README.md'),
      file('tests/test_lenet5_model.py'),
      file('weights/lenet5.safetensors'),
      file('samples/lenet5-input.npy'),
    ];
    expect(clashes(files, scan)).toEqual(['src/lenet5', 'weights/lenet5.safetensors']);
  });

  it('shares src, tests, weights and samples, but not a package at the top', () => {
    const scan = scanOf(['setup.py', 'tests', 'lenet5']);
    expect(clashes([file('lenet5/model.py'), file('tests/test_lenet5_model.py')], scan)).toEqual([
      'lenet5',
    ]);
    expect(clashes([file('tests/test_lenet5_model.py')], scan)).toEqual([]);
  });
});
