export type ShellKind = 'powershell' | 'cmd' | 'posix';

/** How a shell quotes, from its program name. */
export function shellKind(shell: string): ShellKind {
  const name = shell.toLowerCase();
  if (name === 'powershell' || name === 'pwsh') return 'powershell';
  if (name === 'cmd') return 'cmd';
  return 'posix';
}

/** Quotes one argument so the shell passes it through unchanged. */
export function quote(value: string, kind: ShellKind): string {
  if (kind === 'cmd') return `"${value}"`;
  if (kind === 'powershell') return `'${value.replaceAll("'", "''")}'`;
  return `'${value.replaceAll("'", "'\\''")}'`;
}

/**
 * The command line that runs a Python file: with the app's interpreter when it is known,
 * otherwise with the `python` on PATH.
 */
export function pythonCommand(file: string, shell: string, interpreter: string | null): string {
  const kind = shellKind(shell);
  const target = quote(file, kind);
  if (!interpreter) return `${kind === 'posix' ? 'python3' : 'python'} ${target}`;
  const program = quote(interpreter, kind);
  return kind === 'powershell' ? `& ${program} ${target}` : `${program} ${target}`;
}
