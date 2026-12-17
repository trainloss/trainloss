import { REPO_PATTERN } from '@shared/models';
import { assertDatasetPath } from '../datasets';
import { assertModelPath } from '../models';
import { workspacePath } from '../workspace';

async function checkModelSource(source: unknown): Promise<Record<string, unknown>> {
  if (!source || typeof source !== 'object') throw new Error('Invalid model source');
  const { kind, path, repo, revision } = source as Record<string, unknown>;
  if (kind === 'local' && typeof path === 'string') {
    return { kind, path: await assertModelPath(path) };
  }
  if (
    kind === 'hub' &&
    typeof repo === 'string' &&
    REPO_PATTERN.test(repo) &&
    (revision === undefined || (typeof revision === 'string' && /^[\w.-]+$/.test(revision)))
  ) {
    return { kind, repo, revision: revision ?? 'main' };
  }
  throw new Error('Invalid model source');
}

/**
 * Engine methods read files named in their parameters. Before a call is forwarded, a
 * model `source` or `tokenizer` must be a folder the renderer may read or a valid Hub
 * repository, a dataset `path` must be in the open folder or picked in a dialog, and a
 * kernel's `cwd` must be in the open folder.
 */
export async function checkEngineParams(
  params: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const checked = { ...params };
  for (const key of ['source', 'tokenizer'] as const) {
    if (params[key] !== undefined && params[key] !== null) {
      checked[key] = await checkModelSource(params[key]);
    }
  }
  if (params['path'] !== undefined) {
    if (typeof params['path'] !== 'string') throw new Error('Invalid dataset path');
    checked['path'] = await assertDatasetPath(params['path']);
  }
  if (params['cwd'] !== undefined) {
    if (typeof params['cwd'] !== 'string') throw new Error('Invalid working folder');
    checked['cwd'] = await workspacePath(params['cwd']);
  }
  return checked;
}
