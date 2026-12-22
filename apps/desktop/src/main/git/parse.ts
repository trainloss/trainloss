import type { GitChange, GitChangeCode, GitCommit, GitDiffFile } from '@shared/git';

export interface StatusResult {
  oid: string | null;
  branch: string | null;
  upstream: string | null;
  /** The upstream branch exists here; git leaves out the counts while it does not. */
  tracked: boolean;
  ahead: number;
  behind: number;
  staged: GitChange[];
  unstaged: GitChange[];
  conflicted: GitChange[];
}

function code(letter: string): GitChangeCode {
  return 'MADRCTU'.includes(letter) ? (letter as GitChangeCode) : 'M';
}

/**
 * Reads `git status --porcelain=v2 --branch -z`. Entries end with NUL; a rename or copy
 * is followed by its old path as the next entry.
 */
export function parseStatus(text: string): StatusResult {
  const result: StatusResult = {
    oid: null,
    branch: null,
    upstream: null,
    tracked: false,
    ahead: 0,
    behind: 0,
    staged: [],
    unstaged: [],
    conflicted: [],
  };
  const entries = text.split('\0');
  for (let index = 0; index < entries.length; index += 1) {
    const entry = entries[index]!;
    if (!entry) continue;
    if (entry.startsWith('# ')) {
      const [, key, ...rest] = entry.split(' ');
      const value = rest.join(' ');
      if (key === 'branch.oid') result.oid = value === '(initial)' ? null : value;
      else if (key === 'branch.head') result.branch = value === '(detached)' ? null : value;
      else if (key === 'branch.upstream') result.upstream = value;
      else if (key === 'branch.ab') {
        result.tracked = true;
        const match = /^\+(\d+) -(\d+)$/.exec(value);
        if (match) {
          result.ahead = Number(match[1]);
          result.behind = Number(match[2]);
        }
      }
      continue;
    }
    const kind = entry[0];
    if (kind === '?') {
      result.unstaged.push({ path: entry.slice(2), code: '?' });
      continue;
    }
    if (kind === 'u') {
      // u XY sub m1 m2 m3 mW h1 h2 h3 path
      const path = entry.split(' ').slice(10).join(' ');
      result.conflicted.push({ path, code: 'U' });
      continue;
    }
    if (kind === '1' || kind === '2') {
      const fields = entry.split(' ');
      const xy = fields[1] ?? '..';
      // 1 XY sub mH mI mW hH hI path; 2 adds a score field before the path.
      const path = fields.slice(kind === '1' ? 8 : 9).join(' ');
      let from: string | undefined;
      if (kind === '2') {
        from = entries[index + 1];
        index += 1;
      }
      const x = xy[0]!;
      const y = xy[1]!;
      if (x !== '.') result.staged.push({ path, code: code(x), ...(from ? { from } : {}) });
      if (y !== '.') result.unstaged.push({ path, code: code(y) });
    }
  }
  return result;
}

/** Field and record separators for `git log --format`. */
export const FIELD = '\x1f';
export const RECORD = '\x1e';
export const LOG_FORMAT = ['%H', '%h', '%s', '%an', '%aI', '%P', '%b'].join('%x1f') + '%x1e';

/** Reads `git log --format=LOG_FORMAT`. `unpushed` holds the ids the remotes lack. */
export function parseLog(text: string, unpushed: Set<string> | null): GitCommit[] {
  const commits: GitCommit[] = [];
  for (const record of text.split(RECORD)) {
    const trimmed = record.replace(/^\s+/, '');
    if (!trimmed) continue;
    const [sha = '', shortSha = '', subject = '', author = '', date = '', parents = '', body = ''] =
      trimmed.split(FIELD);
    if (!sha) continue;
    commits.push({
      sha,
      shortSha,
      subject,
      body: body.trim(),
      author,
      date,
      merge: parents.trim().split(' ').filter(Boolean).length > 1,
      pushed: unpushed ? !unpushed.has(sha) : true,
    });
  }
  return commits;
}

/** A patch longer than this is cut, so one huge file cannot stall the view. */
export const PATCH_LIMIT = 400_000;

function unquote(path: string): string {
  if (!path.startsWith('"')) return path;
  // C-style quoting with octal escapes for bytes outside ASCII.
  const bytes: number[] = [];
  const body = path.slice(1, -1);
  for (let index = 0; index < body.length; index += 1) {
    const char = body[index]!;
    if (char !== '\\') {
      bytes.push(...Buffer.from(char, 'utf8'));
      continue;
    }
    const next = body[index + 1]!;
    if (/[0-7]/.test(next)) {
      bytes.push(parseInt(body.slice(index + 1, index + 4), 8));
      index += 3;
    } else {
      const escapes: Record<string, string> = { n: '\n', t: '\t', '"': '"', '\\': '\\' };
      bytes.push(...Buffer.from(escapes[next] ?? next, 'utf8'));
      index += 1;
    }
  }
  return Buffer.from(bytes).toString('utf8');
}

function stripPrefix(path: string): string {
  const plain = unquote(path.trim());
  return plain.replace(/^[ab]\//, '');
}

/**
 * Splits `git diff` output into files. Paths come from the `---`/`+++` lines and the
 * rename headers, so names with spaces survive.
 */
export function parseDiff(text: string): GitDiffFile[] {
  const files: GitDiffFile[] = [];
  const chunks = text.split(/^diff --git /m).slice(1);
  for (const chunk of chunks) {
    const lines = chunk.split('\n');
    let oldPath: string | null = null;
    let newPath: string | null = null;
    let renameFrom: string | null = null;
    let renameTo: string | null = null;
    let fileCode: GitDiffFile['code'] = 'M';
    let binary = false;
    let start = lines.length;
    for (let index = 1; index < lines.length; index += 1) {
      const line = lines[index]!;
      if (line.startsWith('@@')) {
        start = index;
        break;
      }
      if (line.startsWith('new file mode')) fileCode = 'A';
      else if (line.startsWith('deleted file mode')) fileCode = 'D';
      else if (line.startsWith('rename from ')) {
        renameFrom = unquote(line.slice(12));
        fileCode = 'R';
      } else if (line.startsWith('rename to ')) renameTo = unquote(line.slice(10));
      else if (line.startsWith('copy from ')) {
        renameFrom = unquote(line.slice(10));
        fileCode = 'C';
      } else if (line.startsWith('copy to ')) renameTo = unquote(line.slice(8));
      else if (line.startsWith('--- '))
        oldPath = line.slice(4) === '/dev/null' ? null : stripPrefix(line.slice(4));
      else if (line.startsWith('+++ '))
        newPath = line.slice(4) === '/dev/null' ? null : stripPrefix(line.slice(4));
      else if (line.startsWith('Binary files ') || line === 'GIT binary patch') binary = true;
    }
    if (!oldPath && !newPath && !renameTo) {
      // A header without ---/+++ lines (binary, mode only): the paths are in the
      // first line, "a/x b/x", which is unambiguous when both halves match.
      const first = lines[0] ?? '';
      const half = (first.length - 1) / 2;
      const candidate = Number.isInteger(half) ? first.slice(half + 1) : first;
      newPath = stripPrefix(candidate);
    }
    const path = renameTo ?? newPath ?? oldPath ?? '';
    const body = lines.slice(start);
    while (body.length && body[body.length - 1] === '') body.pop();
    let additions = 0;
    let deletions = 0;
    for (const line of body) {
      if (line.startsWith('+')) additions += 1;
      else if (line.startsWith('-')) deletions += 1;
    }
    let patch = binary ? '' : body.join('\n');
    let cut = false;
    if (patch.length > PATCH_LIMIT) {
      patch = patch.slice(0, patch.lastIndexOf('\n', PATCH_LIMIT));
      cut = true;
    }
    files.push({
      path,
      ...(renameFrom ? { from: renameFrom } : {}),
      code: fileCode,
      additions,
      deletions,
      binary,
      patch,
      cut,
    });
  }
  return files;
}

/** A diff that shows a new file's whole text as added lines. */
export function addedFileDiff(path: string, text: string): GitDiffFile {
  const lines = text.split('\n');
  if (lines[lines.length - 1] === '') lines.pop();
  let patch = lines.length
    ? `@@ -0,0 +1,${lines.length} @@\n` + lines.map((line) => `+${line}`).join('\n')
    : '';
  let cut = false;
  if (patch.length > PATCH_LIMIT) {
    patch = patch.slice(0, patch.lastIndexOf('\n', PATCH_LIMIT));
    cut = true;
  }
  return { path, code: '?', additions: lines.length, deletions: 0, binary: false, patch, cut };
}
