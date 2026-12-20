import { useLayout } from '../../../state/layout';
import { useTree } from '../../../state/tree';
import { useWorkspace } from '../../../state/workspace';
import { joinPath } from './workspaceScan';

/** How long to wait for the window to hear that the project became the open folder. */
const OPEN_WAIT_MS = 5000;

/** Resolves once `root` is the open folder, or false when that does not happen in time. */
export function whenWorkspaceIs(root: string, waitMs = OPEN_WAIT_MS): Promise<boolean> {
  if (useWorkspace.getState().workspace?.root === root) return Promise.resolve(true);
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      stop();
      resolve(false);
    }, waitMs);
    const stop = useWorkspace.subscribe((state) => {
      if (state.workspace?.root !== root) return;
      clearTimeout(timer);
      stop();
      resolve(true);
    });
  });
}

/**
 * Shows a project that was just written in the open folder: the side bar turns to the
 * Explorer, the folders down to the package open, and the file that opened is selected.
 * `base` is the project's folder inside the open folder, or '' when the project fills it.
 */
export async function showInExplorer(
  root: string,
  base: string,
  packageDir: string,
  opened: string,
): Promise<void> {
  useLayout.setState({ sideView: 'explorer', sideVisible: true });
  const tree = useTree.getState();
  const folders = [...(base ? [base] : []), ...packageDir.split('/').filter(Boolean)];
  // Each listing is read again: the folders that held the project before may be cached.
  await tree.load(root);
  for (let depth = 1; depth <= folders.length; depth += 1) {
    const folder = joinPath(root, folders.slice(0, depth).join('/'));
    await tree.load(folder);
    await tree.expand(folder);
  }
  tree.select(joinPath(root, base ? `${base}/${opened}` : opened));
}
