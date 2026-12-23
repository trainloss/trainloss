import { stat } from 'node:fs/promises';
import { join } from 'node:path';
import type { ModelFile, ModelInfo, ModelTensor } from '@shared/models';
import { weightFiles as weightsIn } from '@shared/model-files';
import { hubSource } from '@shared/models';
import { hubClient } from '../hub';
import { cacheFolder } from './local';
import { headerLength, parseHeader } from './safetensors';

interface HubModel {
  sha: string;
  siblings: { rfilename: string; size?: number }[];
}

async function readRange(url: string, start: number, end: number): Promise<Uint8Array> {
  const response = await hubClient().open(url, { headers: { Range: `bytes=${start}-${end}` } });
  const bytes = new Uint8Array(await response.arrayBuffer());
  // A server that ignores Range sends the whole file; keep only the requested bytes.
  return bytes.byteLength > end - start + 1 ? bytes.subarray(start, end + 1) : bytes;
}

async function remoteHeader(repo: string, sha: string, file: string) {
  const url = `/${repo}/resolve/${sha}/${file}`;
  const length = headerLength(await readRange(url, 0, 7));
  const json = new TextDecoder().decode(await readRange(url, 8, 8 + length - 1));
  return parseHeader(json, length);
}

/** The cache's folder for a commit of a repository, when it holds every one of `files`. */
async function cachedSnapshot(repo: string, sha: string, files: string[]): Promise<string | null> {
  if (!files.length) return null;
  const folder = join(cacheFolder(repo), 'snapshots', sha);
  const present = await Promise.all(
    files.map(async (file) => {
      try {
        return (await stat(join(folder, file))).isFile();
      } catch {
        return false;
      }
    }),
  );
  return present.every(Boolean) ? folder : null;
}

/**
 * Reads a repository's configuration and the safetensors headers of its weights with
 * range requests. Only the headers are downloaded, never the weights.
 */
export async function inspectHub(repo: string, revision: string): Promise<ModelInfo> {
  const client = hubClient();
  const model = await client.json<HubModel>(
    `/api/models/${repo}/revision/${encodeURIComponent(revision)}?blobs=true`,
  );
  const names = new Set(model.siblings.map((sibling) => sibling.rfilename));
  const files: ModelFile[] = model.siblings.map((sibling) => ({
    name: sibling.rfilename,
    size: sibling.size ?? 0,
  }));

  const config = names.has('config.json')
    ? await client.json<Record<string, unknown>>(`/${repo}/resolve/${model.sha}/config.json`)
    : null;

  let weightFiles: string[];
  if (names.has('model.safetensors.index.json')) {
    const index = await client.json<{ weight_map: Record<string, string> }>(
      `/${repo}/resolve/${model.sha}/model.safetensors.index.json`,
    );
    weightFiles = [...new Set(Object.values(index.weight_map))];
  } else {
    weightFiles = [...names].filter((name) => !name.includes('/') && name.endsWith('.safetensors'));
  }

  const [headers, cached] = await Promise.all([
    Promise.all(
      weightFiles.map(async (file) => ({
        file,
        header: await remoteHeader(repo, model.sha, file),
      })),
    ),
    cachedSnapshot(
      repo,
      model.sha,
      // PyTorch weights have no header to read here, but the engine runs them.
      weightFiles.length ? weightFiles : (weightsIn(files)?.files.map((file) => file.name) ?? []),
    ),
  ]);
  const tensors: ModelTensor[] = headers.flatMap(({ file, header }) =>
    header.tensors.map(({ name, dtype, shape }) => ({ name, dtype, shape, file })),
  );

  return {
    source: hubSource(repo, revision),
    name: repo,
    path: null,
    config,
    tensors,
    files,
    hasTokenizer: ['tokenizer.json', 'tokenizer.model', 'vocab.json'].some((name) =>
      names.has(name),
    ),
    revision: model.sha,
    cached,
  };
}
