import { spawn } from 'node:child_process';

/**
 * Ends a process and the processes it started. On macOS and Linux a process started with
 * `detached: true` leads its own group, and the whole group is signalled.
 */
export function killTree(pid: number): void {
  if (process.platform === 'win32') {
    spawn('taskkill', ['/pid', String(pid), '/T', '/F'], { windowsHide: true });
    return;
  }
  try {
    process.kill(-pid, 'SIGKILL');
  } catch {
    try {
      process.kill(pid, 'SIGKILL');
    } catch {
      // Already gone.
    }
  }
}
