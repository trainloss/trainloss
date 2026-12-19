/** One line of a unified diff as the diff view draws it. */
export interface DiffRow {
  kind: 'hunk' | 'context' | 'add' | 'del' | 'note';
  /** Line number in the old file. */
  old: number | null;
  /** Line number in the new file. */
  new: number | null;
  text: string;
}

const HUNK = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@ ?(.*)$/;

/** Numbers each line of a patch with its place in the old and the new file. */
export function diffRows(patch: string): DiffRow[] {
  const rows: DiffRow[] = [];
  let oldLine = 0;
  let newLine = 0;
  for (const line of patch.split('\n')) {
    const hunk = HUNK.exec(line);
    if (hunk) {
      oldLine = Number(hunk[1]);
      newLine = Number(hunk[2]);
      rows.push({ kind: 'hunk', old: null, new: null, text: hunk[3] ?? '' });
    } else if (line.startsWith('+')) {
      rows.push({ kind: 'add', old: null, new: newLine++, text: line.slice(1) });
    } else if (line.startsWith('-')) {
      rows.push({ kind: 'del', old: oldLine++, new: null, text: line.slice(1) });
    } else if (line.startsWith('\\')) {
      rows.push({ kind: 'note', old: null, new: null, text: line.slice(2) });
    } else if (rows.length) {
      rows.push({ kind: 'context', old: oldLine++, new: newLine++, text: line.slice(1) });
    }
  }
  return rows;
}

/** "3m", "5h", "2d": how long ago, short enough for a list. */
export function compactAge(iso: string, now = Date.now()): string {
  const seconds = Math.max(0, (now - new Date(iso).getTime()) / 1000);
  if (!Number.isFinite(seconds)) return '';
  if (seconds < 60) return 'now';
  const minutes = seconds / 60;
  if (minutes < 60) return `${Math.floor(minutes)}m`;
  const hours = minutes / 60;
  if (hours < 24) return `${Math.floor(hours)}h`;
  const days = hours / 24;
  if (days < 7) return `${Math.floor(days)}d`;
  if (days < 30) return `${Math.floor(days / 7)}w`;
  if (days < 365) return `${Math.floor(days / 30)}mo`;
  return `${Math.floor(days / 365)}y`;
}

/** The file name and its folder, for a row that shows them apart. */
export function splitPath(path: string): { name: string; dir: string } {
  const trimmed = path.replace(/\/$/, '');
  const slash = trimmed.lastIndexOf('/');
  const name = slash === -1 ? trimmed : trimmed.slice(slash + 1);
  return {
    name: path.endsWith('/') ? `${name}/` : name,
    dir: slash === -1 ? '' : trimmed.slice(0, slash),
  };
}
