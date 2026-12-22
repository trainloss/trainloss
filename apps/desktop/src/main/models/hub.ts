import { stat } from 'node:fs/promises';
import { join } from 'node:path';
import { net } from 'electron';
import type { ModelFile, ModelInfo, ModelTensor } from '@shared/models';
import { hubSource } from '@shared/models';
import { readSecret } from '../secrets';
import { huggingFaceCache } from './local';
import { headerLength, parseHeader } from './safetensors';

const HUB = 'https://huggingface.co';

interface HubModel {
  sha: string;
  siblings: { rfilename: string; size?: number }[];
}

async function hubFetch(path: string, range?: [number, number]): Promise<Response> {
  const headers: Record<string, string> = {};
  const token = await readSecret('huggingface.token');
  if (token) headers['Authorization'] = `Bearer ${token}`;
  if (range) headers['Range'] = `bytes=${range[0]}-${range[1]}`;
  const response = await net.fetch(`${HUB}${path}`, { headers });
  if (response.status === 401 || response.status === 403) {
    throw new Error(
      token
        ? 'The Hugging Face token in Settings cannot access this repository'
        : 'This repository needs a Hugging Face token, which you can add in Settings',
    );
  }
  if (response.status === 404) throw new Error('Not found on the Hugging Face Hub');
  if (!response.ok) throw new Error(`The Hugging Face Hub returned status ${response.status}`);
  return response;
}

async function readRange(url: string, start: number, end: number): Promise<Uint8Array> {
  const response = await hubFetch(url, [start, end]);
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

/**
 * Reads a repository's configuration and the safetensors headers of its weights with
 * range requests. Only the headers are downloaded, never the weights.
 */
/** The cache's folder for a commit of a repository, when it holds every one of `files`. */
async function cachedSnapshot(repo: string, sha: string, files: string[]): Promise<string | null> {
  if (!files.length) return null;
  const folder = join(
    huggingFaceCache(),
    `models--${repo.split('/').join('--')}`,
    'snapshots',
    sha,
  );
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

export async function inspectHub(repo: string, revision: string): Promise<ModelInfo> {
  const model = (await (
    await hubFetch(`/api/models/${repo}/revision/${encodeURIComponent(revision)}?blobs=true`)
  ).json()) as HubModel;
  const names = new Set(model.siblings.map((sibling) => sibling.rfilename));
  const files: ModelFile[] = model.siblings.map((sibling) => ({
    name: sibling.rfilename,
    size: sibling.size ?? 0,
  }));

  const config = names.has('config.json')
    ? ((await (await hubFetch(`/${repo}/resolve/${model.sha}/config.json`)).json()) as Record<
        string,
        unknown
      >)
    : null;

  let weightFiles: string[];
  if (names.has('model.safetensors.index.json')) {
    const index = (await (
      await hubFetch(`/${repo}/resolve/${model.sha}/model.safetensors.index.json`)
    ).json()) as { weight_map: Record<string, string> };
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
    cachedSnapshot(repo, model.sha, weightFiles),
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
