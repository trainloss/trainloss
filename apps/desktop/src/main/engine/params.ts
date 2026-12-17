import { REPO_PATTERN } from '@shared/models';
import { assertModelPath } from '../models';

/**
 * Engine methods read model files named in their parameters. Before a call is forwarded,
 * a local `source` must point inside a folder the renderer may read, and a Hub `source`
 * must name a valid repository.
 */
export async function checkEngineParams(
  params: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const source = params['source'];
  if (source === undefined) return params;
  if (!source || typeof source !== 'object') throw new Error('Invalid model source');
  const { kind, path, repo, revision } = source as Record<string, unknown>;
  if (kind === 'local' && typeof path === 'string') {
    return { ...params, source: { kind, path: await assertModelPath(path) } };
  }
  if (
    kind === 'hub' &&
    typeof repo === 'string' &&
    REPO_PATTERN.test(repo) &&
    (revision === undefined || (typeof revision === 'string' && /^[\w.-]+$/.test(revision)))
  ) {
    return { ...params, source: { kind, repo, revision: revision ?? 'main' } };
  }
  throw new Error('Invalid model source');
}
