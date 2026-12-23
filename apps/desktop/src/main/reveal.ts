import { shell } from 'electron';
import { assertDatasetPath } from './datasets';
import { assertModelPath } from './models';
import { revealEntry } from './workspace';

/**
 * Shows a file or folder in the system's file manager: one in the open folder, or a model or
 * dataset elsewhere that TrainLoss may read.
 */
export async function reveal(path: string): Promise<void> {
  try {
    await revealEntry(path);
  } catch (outside) {
    const allowed = await assertModelPath(path)
      .catch(() => assertDatasetPath(path))
      .catch(() => null);
    if (!allowed) throw outside;
    shell.showItemInFolder(allowed);
  }
}
