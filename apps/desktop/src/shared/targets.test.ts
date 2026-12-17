import { describe, expect, it } from 'vitest';
import { expandCommand, missingFields, parseTargets, TARGETS_STARTER } from './targets';

describe('parseTargets', () => {
  it('reads targets with optional fetch commands', () => {
    const text = JSON.stringify({
      targets: [
        { name: 'gpu', run: 'ssh gpu "python {file}"', fetch: 'scp -r gpu:runs .' },
        { name: 'cluster-a100', run: 'sbatch train.sh' },
      ],
    });
    expect(parseTargets(text)).toEqual({
      targets: [
        { name: 'gpu', run: 'ssh gpu "python {file}"', fetch: 'scp -r gpu:runs .' },
        { name: 'cluster-a100', run: 'sbatch train.sh' },
      ],
      error: null,
    });
  });

  it('parses the starter file', () => {
    const { targets, error } = parseTargets(TARGETS_STARTER);
    expect(error).toBeNull();
    expect(targets[0]!.run).toBe('ssh gpu "cd ~/{name} && python {file}"');
  });

  it('reports the first problem and ignores the file', () => {
    expect(parseTargets('{').error).toMatch(/is not valid JSON/);
    expect(parseTargets('{}').error).toMatch(/needs a "targets" list/);
    expect(parseTargets('{"targets":[{"run":"x"}]}').error).toMatch(/Target 1 .* needs a "name"/);
    expect(parseTargets('{"targets":[{"name":"a/b","run":"x"}]}').error).toMatch(/needs a "name"/);
    expect(parseTargets('{"targets":[{"name":"a"}]}').error).toMatch(/needs a "run" command/);
    expect(parseTargets('{"targets":[{"name":"a","run":"x","fetch":3}]}').error).toMatch(
      /"fetch" that is not a command/,
    );
    expect(parseTargets('{"targets":[{"name":"a","run":"x"},{"name":"a","run":"y"}]}')).toEqual({
      targets: [],
      error: '.trainloss/targets.json names "a" twice',
    });
  });
});

describe('expandCommand', () => {
  it('fills known fields and leaves other braces alone', () => {
    expect(
      expandCommand('ssh gpu "cd ~/{name} && python {file} --cfg {x}"', {
        file: 'train/main.py',
        name: 'smol',
      }),
    ).toBe('ssh gpu "cd ~/smol && python train/main.py --cfg {x}"');
  });

  it('lists fields with no value', () => {
    expect(missingFields('scp {file} gpu:{folder}', { folder: '/p', name: 'p' })).toEqual(['file']);
    expect(missingFields('scp -r gpu:runs .', {})).toEqual([]);
  });
});
