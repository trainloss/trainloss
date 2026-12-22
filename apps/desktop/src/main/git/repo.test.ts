import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import { commitMessage, stagedPaths, type ReadyOverview } from '@shared/git';
import {
  abortOperation,
  commit,
  commitDetail,
  continueOperation,
  createBranch,
  diffFile,
  discard,
  initRepo,
  markResolved,
  overview,
  pull,
  push,
  reword,
  squash,
  stage,
  switchBranch,
  uncommit,
  unstage,
} from './repo';

// Each test runs dozens of git commands, which take a while on Windows.
vi.setConfig({ testTimeout: 60_000, hookTimeout: 60_000 });

let base: string;
const saved: Record<string, string | undefined> = {};

beforeAll(() => {
  base = mkdtempSync(join(tmpdir(), 'trainloss-git-'));
  // The tests never read or change the user's own git settings.
  const isolated = {
    GIT_CONFIG_GLOBAL: join(base, 'gitconfig'),
    GIT_CONFIG_NOSYSTEM: '1',
  };
  writeFileSync(isolated.GIT_CONFIG_GLOBAL, '[init]\n\tdefaultBranch = main\n');
  for (const [key, value] of Object.entries(isolated)) {
    saved[key] = process.env[key];
    process.env[key] = value;
  }
});

afterAll(() => {
  for (const [key, value] of Object.entries(saved)) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  rmSync(base, { recursive: true, force: true });
});

function run(cwd: string, ...args: string[]): string {
  return execFileSync('git', args, { cwd, encoding: 'utf8' });
}

function identify(dir: string, name = 'Ada') {
  run(dir, 'config', 'user.name', name);
  run(dir, 'config', 'user.email', `${name.toLowerCase()}@example.com`);
}

async function fresh(name: string): Promise<string> {
  const dir = join(base, name);
  mkdirSync(dir, { recursive: true });
  expect((await initRepo(dir)).ok).toBe(true);
  identify(dir);
  return dir;
}

async function ready(dir: string): Promise<ReadyOverview> {
  const view = await overview(dir);
  if (view.state !== 'ready') throw new Error(`not ready: ${view.state}`);
  return view;
}

describe('a local repository', () => {
  it('reports a folder outside any repository', async () => {
    const dir = mkdtempSync(join(base, 'plain-'));
    expect(await overview(dir)).toEqual({ state: 'no-repo', folder: dir });
    expect(await overview(null)).toEqual({ state: 'no-folder' });
  });

  it('commits everything when nothing is staged, and only what is staged otherwise', async () => {
    const dir = await fresh('commits');
    let view = await ready(dir);
    expect(view).toMatchObject({ unborn: true, branch: 'main', commits: [] });

    writeFileSync(join(dir, 'train.py'), 'lr = 1e-3\n');
    writeFileSync(join(dir, 'README.md'), '# run\n');
    view = await ready(dir);
    expect(view.unstaged.map((change) => change.code)).toEqual(['?', '?']);
    expect(await commit(dir, '')).toMatchObject({
      ok: false,
      message: 'Write a commit message first',
    });
    expect(await commit(dir, 'Start the project')).toEqual({
      ok: true,
      message: 'Committed 2 files',
    });

    writeFileSync(join(dir, 'train.py'), 'lr = 3e-4\n');
    writeFileSync(join(dir, 'README.md'), '# runs\n');
    await stage(dir, ['train.py']);
    view = await ready(dir);
    expect(view.staged).toEqual([{ path: 'train.py', code: 'M' }]);
    expect(await commit(dir, 'Lower the learning rate\n\nThe loss spiked.')).toMatchObject({
      ok: true,
      message: 'Committed 1 file',
    });
    view = await ready(dir);
    expect(view.unstaged).toEqual([{ path: 'README.md', code: 'M' }]);
    expect(view.commits.map((entry) => entry.subject)).toEqual([
      'Lower the learning rate',
      'Start the project',
    ]);
    // No remote: every commit can still be changed.
    expect(view.commits.every((entry) => !entry.pushed)).toBe(true);

    const detail = await commitDetail(view.root, view.commits[0]!.sha);
    expect(detail).toMatchObject({ body: 'The loss spiked.', email: 'ada@example.com' });
    expect(detail.files.map((file) => [file.path, file.additions, file.deletions])).toEqual([
      ['train.py', 1, 1],
    ]);
    const root = await commitDetail(view.root, view.commits[1]!.sha);
    expect(root.files.map((file) => file.path).sort()).toEqual(['README.md', 'train.py']);
  });

  it('stages, unstages, diffs and discards', async () => {
    const dir = await fresh('changes');
    writeFileSync(join(dir, 'a.txt'), 'one\n');
    await commit(dir, 'First');
    writeFileSync(join(dir, 'a.txt'), 'two\n');
    writeFileSync(join(dir, 'new.txt'), 'hello\nworld\n');

    expect((await diffFile(dir, 'a.txt', 'unstaged')).patch).toContain('+two');
    expect(await diffFile(dir, 'new.txt', 'unstaged')).toMatchObject({ code: '?', additions: 2 });

    await stage(dir, ['a.txt']);
    expect((await diffFile(dir, 'a.txt', 'staged')).patch).toContain('-one');
    await unstage(dir, ['a.txt']);
    expect((await ready(dir)).staged).toEqual([]);

    await discard(dir, ['a.txt', 'new.txt']);
    expect(readFileSync(join(dir, 'a.txt'), 'utf8')).toBe('one\n');
    expect(existsSync(join(dir, 'new.txt'))).toBe(false);
    await expect(discard(dir, ['../outside'])).rejects.toThrow();
  });

  it('keeps what is staged when later edits are discarded', async () => {
    const dir = await fresh('staged-kept');
    writeFileSync(join(dir, 'a.txt'), 'one\n');
    await commit(dir, 'First');
    writeFileSync(join(dir, 'a.txt'), 'two\n');
    writeFileSync(join(dir, 'new.txt'), 'two\n');
    await stage(dir, ['a.txt', 'new.txt']);
    writeFileSync(join(dir, 'a.txt'), 'three\n');
    writeFileSync(join(dir, 'new.txt'), 'three\n');
    expect(await discard(dir, ['a.txt', 'new.txt'])).toMatchObject({ ok: true });
    for (const name of ['a.txt', 'new.txt']) {
      expect(readFileSync(join(dir, name), 'utf8')).toBe('two\n');
    }
    expect(await ready(dir)).toMatchObject({
      staged: [
        { path: 'a.txt', code: 'M' },
        { path: 'new.txt', code: 'A' },
      ],
      unstaged: [],
    });
  });

  it('keeps ignored files and other repositories when a new folder is discarded', async () => {
    const dir = await fresh('new-folders');
    writeFileSync(join(dir, '.gitignore'), '*.pt\n');
    await commit(dir, 'First');
    mkdirSync(join(dir, 'runs', 'a'), { recursive: true });
    writeFileSync(join(dir, 'runs', 'a', 'log.txt'), 'x\n');
    writeFileSync(join(dir, 'runs', 'a', 'model.pt'), 'weights\n');
    mkdirSync(join(dir, 'cloned'));
    run(join(dir, 'cloned'), 'init', '-q');
    writeFileSync(join(dir, 'cloned', 'work.txt'), 'x\n');

    const { unstaged } = await ready(dir);
    expect(unstaged.map((change) => change.path)).toEqual(['cloned/', 'runs/']);
    expect((await diffFile(dir, 'runs/', 'unstaged')).folder).toEqual({
      files: ['runs/a/log.txt'],
      total: 1,
    });
    expect((await diffFile(dir, 'cloned/', 'unstaged')).folder!.files).toEqual(['cloned/']);
    expect(await discard(dir, ['cloned/', 'runs/'])).toEqual({
      ok: false,
      message: 'cloned is a Git repository of its own, so it was kept',
    });
    expect(existsSync(join(dir, 'runs', 'a', 'log.txt'))).toBe(false);
    expect(existsSync(join(dir, 'runs', 'a', 'model.pt'))).toBe(true);
    expect(existsSync(join(dir, 'cloned', 'work.txt'))).toBe(true);
  });

  it('takes a name with brackets as it is, not as a pattern', async () => {
    const dir = await fresh('brackets');
    for (const name of ['run[1].txt', 'run1.txt']) writeFileSync(join(dir, name), 'one\n');
    await commit(dir, 'First');
    for (const name of ['run[1].txt', 'run1.txt']) writeFileSync(join(dir, name), 'two\n');
    await stage(dir, ['run[1].txt']);
    expect((await ready(dir)).staged).toEqual([{ path: 'run[1].txt', code: 'M' }]);
    await unstage(dir, ['run[1].txt']);
    await discard(dir, ['run[1].txt']);
    expect(readFileSync(join(dir, 'run[1].txt'), 'utf8')).toBe('one\n');
    expect(readFileSync(join(dir, 'run1.txt'), 'utf8')).toBe('two\n');
  });

  it('takes more files than fit in one command', async () => {
    const dir = await fresh('many');
    const names = Array.from({ length: 300 }, (_, n) => `${'long'.repeat(30)}-${n}.txt`);
    for (const name of names) writeFileSync(join(dir, name), '');
    expect(await stage(dir, names)).toMatchObject({ ok: true });
    expect((await ready(dir)).staged).toHaveLength(300);
    expect(await unstage(dir, names)).toMatchObject({ ok: true });
    expect((await ready(dir)).staged).toEqual([]);
  });

  it('unstages both halves of a rename', async () => {
    const dir = await fresh('renames');
    writeFileSync(join(dir, 'old.py'), 'one\ntwo\nthree\n');
    await commit(dir, 'First');
    run(dir, 'mv', 'old.py', 'new.py');
    const { staged } = await ready(dir);
    expect(staged).toEqual([{ path: 'new.py', code: 'R', from: 'old.py' }]);
    await unstage(dir, staged.flatMap(stagedPaths));
    const view = await ready(dir);
    expect(view.staged).toEqual([]);
    expect(view.unstaged).toEqual([
      { path: 'old.py', code: 'D' },
      { path: 'new.py', code: '?' },
    ]);
  });

  it('undoes, rewords and folds unpushed commits without touching staged work', async () => {
    const dir = await fresh('rewrite');
    for (const n of [1, 2, 3, 4]) {
      writeFileSync(join(dir, `f${n}.txt`), `${n}\n`);
      await commit(dir, `Commit ${n}`);
    }
    let view = await ready(dir);
    expect(await reword(dir, view.commits[1]!.sha, 'x')).toMatchObject({ ok: false });

    identify(dir, 'Grace');
    const message = 'Add file four\n\nIt was missing.';
    expect(await reword(dir, view.commits[0]!.sha, message)).toMatchObject({ ok: true });
    view = await ready(dir);
    expect(view.commits[0]).toMatchObject({
      subject: 'Add file four',
      body: 'It was missing.',
      author: 'Ada',
    });
    expect(commitMessage(view.commits[0]!)).toBe(message);

    writeFileSync(join(dir, 'staged.txt'), 'keep\n');
    await stage(dir, ['staged.txt']);
    expect(await squash(dir, 3, 'Files two to four')).toMatchObject({
      ok: true,
      message: 'Folded 3 commits into one',
    });
    view = await ready(dir);
    expect(view.commits.map((entry) => entry.subject)).toEqual(['Files two to four', 'Commit 1']);
    expect(view.staged).toEqual([{ path: 'staged.txt', code: 'A' }]);
    expect(run(dir, 'show', '--name-only', '--format=', 'HEAD').trim().split('\n').sort()).toEqual([
      'f2.txt',
      'f3.txt',
      'f4.txt',
    ]);

    expect(await uncommit(dir)).toMatchObject({ ok: true });
    view = await ready(dir);
    expect(view.commits.map((entry) => entry.subject)).toEqual(['Commit 1']);
    expect(view.staged.map((change) => change.path).sort()).toEqual([
      'f2.txt',
      'f3.txt',
      'f4.txt',
      'staged.txt',
    ]);
    expect(await uncommit(dir)).toMatchObject({
      ok: false,
      message: 'The first commit cannot be undone',
    });
  });

  it('creates and switches branches', async () => {
    const dir = await fresh('branches');
    writeFileSync(join(dir, 'a.txt'), 'a\n');
    await commit(dir, 'First');
    expect(await createBranch(dir, 'bad name')).toMatchObject({ ok: false });
    expect(await createBranch(dir, 'experiment/lr')).toMatchObject({ ok: true });
    let view = await ready(dir);
    expect(view.branch).toBe('experiment/lr');
    expect(view.branches.sort()).toEqual(['experiment/lr', 'main']);
    await switchBranch(dir, 'main');
    view = await ready(dir);
    expect(view.branch).toBe('main');
  });

  it('asks for a name and email when git has none', async () => {
    const dir = join(base, 'anonymous');
    execFileSync('git', ['init', '-q', dir]);
    run(dir, 'config', 'user.useConfigOnly', 'true');
    writeFileSync(join(dir, 'a.txt'), 'a\n');
    expect(await commit(dir, 'First')).toMatchObject({ ok: false, needsIdentity: true });
  });
});

describe('a repository with a remote', () => {
  let remote: string;
  let mine: string;
  let theirs: string;

  beforeAll(async () => {
    remote = join(base, 'remote.git');
    execFileSync('git', ['init', '-q', '--bare', '-b', 'main', remote]);
    mine = join(base, 'mine');
    theirs = join(base, 'theirs');
    execFileSync('git', ['clone', '-q', remote, mine]);
    execFileSync('git', ['clone', '-q', remote, theirs]);
    identify(mine);
    identify(theirs, 'Grace');
  });

  it('publishes a new branch and marks pushed commits', async () => {
    writeFileSync(join(mine, 'config.yaml'), 'lr: 0.001\nsteps: 100\n');
    await commit(mine, 'Add the config');
    let view = await ready(mine);
    expect(view.upstream).toBeNull();
    expect(view.commits[0]!.pushed).toBe(false);
    expect(await push(mine)).toMatchObject({ ok: true, message: 'Pushed main to origin/main' });
    view = await ready(mine);
    expect(view).toMatchObject({ upstream: 'origin/main', ahead: 0, behind: 0 });
    expect(view.commits[0]!.pushed).toBe(true);
    expect(await uncommit(mine)).toMatchObject({
      ok: false,
      message: 'That commit is already pushed',
    });
  });

  it('asks about uncommitted changes, then pulls with them put aside', async () => {
    await pull(theirs, 'stash');
    writeFileSync(join(theirs, 'notes.md'), 'from grace\n');
    await commit(theirs, 'Add notes');
    expect((await push(theirs)).ok).toBe(true);

    writeFileSync(join(mine, 'scratch.txt'), 'mine\n');
    const asked = await pull(mine, 'ask');
    expect(asked).toMatchObject({ ok: false, ask: { files: 1, canAmend: false } });
    expect(await pull(mine, 'stash')).toMatchObject({
      ok: true,
      message: 'Pulled 1 commit from origin/main',
    });
    expect(readFileSync(join(mine, 'scratch.txt'), 'utf8')).toBe('mine\n');
    expect(run(mine, 'stash', 'list')).toBe('');
    rmSync(join(mine, 'scratch.txt'));
  });

  it('stops on conflicts, keeps the put-aside changes and brings them back when finished', async () => {
    writeFileSync(join(theirs, 'config.yaml'), 'lr: 0.01\nsteps: 100\n');
    await pull(theirs, 'stash');
    await commit(theirs, 'Raise the learning rate');
    expect((await push(theirs)).ok).toBe(true);

    writeFileSync(join(mine, 'config.yaml'), 'lr: 0.0001\nsteps: 100\n');
    await commit(mine, 'Lower the learning rate');
    writeFileSync(join(mine, 'wip.txt'), 'unfinished\n');

    const pulled = await pull(mine, 'stash');
    expect(pulled).toMatchObject({ ok: false, conflicts: ['config.yaml'] });
    let view = await ready(mine);
    expect(view.stopped).toMatchObject({ op: 'merge', what: 'origin/main', stashed: true });
    expect(existsSync(join(mine, 'wip.txt'))).toBe(false);

    expect(await markResolved(mine, 'config.yaml')).toMatchObject({ ok: false });
    expect(await continueOperation(mine)).toMatchObject({ ok: false, conflicts: ['config.yaml'] });
    writeFileSync(join(mine, 'config.yaml'), 'lr: 0.001\nsteps: 100\n');
    expect(await markResolved(mine, 'config.yaml')).toMatchObject({ ok: true });
    expect(await continueOperation(mine)).toMatchObject({
      ok: true,
      message: 'Finished the merge',
    });
    view = await ready(mine);
    expect(view.stopped).toBeNull();
    expect(view.commits[0]!.merge).toBe(true);
    expect((await commitDetail(view.root, view.commits[0]!.sha)).body).toBe('');
    // The branch's own line: the merge, then this clone's commits, pushed ones last.
    expect(view.commits.map((entry) => [entry.subject, entry.pushed])).toEqual([
      ["Merge remote-tracking branch 'origin/main'", false],
      ['Lower the learning rate', false],
      ['Add notes', true],
      ['Add the config', true],
    ]);
    expect(readFileSync(join(mine, 'wip.txt'), 'utf8')).toBe('unfinished\n');
    expect((await push(mine)).ok).toBe(true);
  });

  it('aborts a stopped merge and restores the folder', async () => {
    await pull(theirs, 'stash');
    writeFileSync(join(theirs, 'config.yaml'), 'lr: 0.5\nsteps: 100\n');
    await commit(theirs, 'Theirs');
    expect((await push(theirs)).ok).toBe(true);

    writeFileSync(join(mine, 'config.yaml'), 'lr: 0.25\nsteps: 100\n');
    await commit(mine, 'Mine');
    writeFileSync(join(mine, 'wip.txt'), 'more\n');
    expect((await pull(mine, 'stash')).conflicts).toEqual(['config.yaml']);
    expect(await abortOperation(mine)).toMatchObject({ ok: true, message: 'Aborted the merge' });
    const view = await ready(mine);
    expect(view.stopped).toBeNull();
    expect(readFileSync(join(mine, 'config.yaml'), 'utf8')).toBe('lr: 0.25\nsteps: 100\n');
    expect(readFileSync(join(mine, 'wip.txt'), 'utf8')).toBe('more\n');
    expect(view.behind).toBe(1);
  });

  it('refuses to push over commits it does not have', async () => {
    expect(await push(mine)).toMatchObject({
      ok: false,
      message: 'origin/main has commits this branch does not. Pull first.',
    });
  });
});
