import { describe, expect, it } from 'vitest';
import { addedFileDiff, parseDiff, parseLog, parseStatus, FIELD, RECORD } from './parse';

describe('parseStatus', () => {
  it('reads the branch, changes, renames, conflicts and untracked files', () => {
    const text = [
      '# branch.oid 1234567890abcdef',
      '# branch.head main',
      '# branch.upstream origin/main',
      '# branch.ab +2 -1',
      '1 M. N... 100644 100644 100644 aaa bbb staged.py',
      '1 .M N... 100644 100644 100644 aaa bbb notes with spaces.md',
      '1 MM N... 100644 100644 100644 aaa bbb both.txt',
      '2 R. N... 100644 100644 100644 aaa bbb R100 new name.py',
      'old name.py',
      'u UU N... 100644 100644 100644 100644 a b c clash.py',
      '? data/',
      '',
    ].join('\0');
    const status = parseStatus(text);
    expect(status).toMatchObject({ branch: 'main', upstream: 'origin/main', ahead: 2, behind: 1 });
    expect(status.staged).toEqual([
      { path: 'staged.py', code: 'M' },
      { path: 'both.txt', code: 'M' },
      { path: 'new name.py', code: 'R', from: 'old name.py' },
    ]);
    expect(status.unstaged).toEqual([
      { path: 'notes with spaces.md', code: 'M' },
      { path: 'both.txt', code: 'M' },
      { path: 'data/', code: '?' },
    ]);
    expect(status.conflicted).toEqual([{ path: 'clash.py', code: 'U' }]);
  });

  it('knows a repository with no commit and a detached HEAD', () => {
    expect(parseStatus('# branch.oid (initial)\0# branch.head main\0')).toMatchObject({
      oid: null,
      branch: 'main',
    });
    expect(parseStatus('# branch.oid abc\0# branch.head (detached)\0').branch).toBeNull();
  });
});

describe('parseLog', () => {
  const record = (sha: string, parents: string, body = '') =>
    [
      sha,
      sha.slice(0, 3),
      `subject ${sha}`,
      'Ada',
      '2026-12-18T10:00:00+00:00',
      parents,
      body,
    ].join(FIELD) + RECORD;

  it('marks merges and pushed commits', () => {
    const commits = parseLog(
      `${record('aaaa', 'bbbb cccc')}\n${record('bbbb', 'dddd')}`,
      new Set(['aaaa']),
    );
    expect(commits.map((commit) => [commit.sha, commit.merge, commit.pushed])).toEqual([
      ['aaaa', true, false],
      ['bbbb', false, true],
    ]);
  });

  it('reads the description under the subject', () => {
    const [described, plain] = parseLog(
      `${record('aaaa', 'bbbb', 'Two lines\nof it.\n\nAnd a trailer: yes\n')}\n${record('bbbb', '')}`,
      null,
    );
    expect(described!.body).toBe('Two lines\nof it.\n\nAnd a trailer: yes');
    expect(plain!.body).toBe('');
  });
});

describe('parseDiff', () => {
  it('splits files and counts lines', () => {
    const text = [
      'diff --git a/train.py b/train.py',
      'index 1..2 100644',
      '--- a/train.py',
      '+++ b/train.py',
      '@@ -1,2 +1,2 @@',
      ' import torch',
      '-lr = 1e-3',
      '+lr = 3e-4',
      'diff --git a/my notes.md b/my notes.md',
      'new file mode 100644',
      'index 0..3',
      '--- /dev/null',
      '+++ b/my notes.md',
      '@@ -0,0 +1 @@',
      '+hello',
      'diff --git a/old.py b/new.py',
      'similarity index 90%',
      'rename from old.py',
      'rename to new.py',
      'diff --git a/w.bin b/w.bin',
      'index 1..2 100644',
      'Binary files a/w.bin and b/w.bin differ',
      '',
    ].join('\n');
    const files = parseDiff(text);
    expect(
      files.map((file) => [file.path, file.code, file.additions, file.deletions, file.binary]),
    ).toEqual([
      ['train.py', 'M', 1, 1, false],
      ['my notes.md', 'A', 1, 0, false],
      ['new.py', 'R', 0, 0, false],
      ['w.bin', 'M', 0, 0, true],
    ]);
    expect(files[2]!.from).toBe('old.py');
    expect(files[0]!.patch.split('\n')[0]).toBe('@@ -1,2 +1,2 @@');
  });

  it('reads quoted paths', () => {
    const files = parseDiff(
      'diff --git "a/caf\\303\\251.py" "b/caf\\303\\251.py"\n--- "a/caf\\303\\251.py"\n+++ "b/caf\\303\\251.py"\n@@ -1 +1 @@\n-a\n+b\n',
    );
    expect(files[0]!.path).toBe('café.py');
  });
});

describe('addedFileDiff', () => {
  it('shows every line as added', () => {
    expect(addedFileDiff('a.txt', 'x\ny\n')).toMatchObject({
      additions: 2,
      patch: '@@ -0,0 +1,2 @@\n+x\n+y',
    });
  });
});
