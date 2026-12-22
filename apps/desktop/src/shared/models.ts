/** Types for model inspection, shared by the main process and the renderer. */

export interface ModelTensor {
  name: string;
  dtype: string;
  shape: number[];
  /** The safetensors file that stores it, relative to the model folder. */
  file: string;
}

export interface ModelFile {
  name: string;
  size: number;
}

export interface ModelInfo {
  source: string;
  name: string;
  /** The folder or file on disk, or null for models read from the Hugging Face Hub. */
  path: string | null;
  config: Record<string, unknown> | null;
  tensors: ModelTensor[];
  files: ModelFile[];
  hasTokenizer: boolean;
  /** The Hub commit the files were read from. */
  revision: string | null;
  /**
   * For a Hub model, the commit's folder in the local Hugging Face cache when it holds
   * every weight file, so the weights are read from disk.
   */
  cached?: string | null;
}

export type ModelSource =
  { kind: 'local'; path: string } | { kind: 'hub'; repo: string; revision: string };

const HUB_PREFIX = 'hf:';
export const REPO_PATTERN = /^[A-Za-z0-9][\w.-]*\/[\w.-]+$/;
const REVISION_PATTERN = /^[\w.-]+$/;

export function hubSource(repo: string, revision = 'main'): string {
  return revision === 'main' ? `${HUB_PREFIX}${repo}` : `${HUB_PREFIX}${repo}@${revision}`;
}

/** A repository's folder in the Hugging Face cache, `models--org--name`, as `org/name`. */
export function cacheFolderRepo(name: string): string | null {
  if (!name.startsWith('models--')) return null;
  return name.slice('models--'.length).split('--').join('/');
}

const CODE_PREFIX = 'notebook:';

/** A model class defined in a notebook or Python file, as `notebook:<path>#<class>`. */
export function notebookModelSource(path: string, className: string): string {
  return `${CODE_PREFIX}${path}#${className}`;
}

export function parseNotebookModelSource(
  source: string,
): { path: string; className: string } | null {
  if (!source.startsWith(CODE_PREFIX)) return null;
  const rest = source.slice(CODE_PREFIX.length);
  const hash = rest.lastIndexOf('#');
  if (hash < 0) return null;
  return { path: rest.slice(0, hash), className: rest.slice(hash + 1) };
}

/** Prefix of the built-in networks drawn from their papers, which have no files. */
const BUILTIN_PREFIX = 'builtin:';

export function parseModelSource(source: string): ModelSource {
  if (source.startsWith(BUILTIN_PREFIX)) throw new Error('Built-in models have no files to read');
  if (!source.startsWith(HUB_PREFIX)) return { kind: 'local', path: source };
  const [repo = '', revision = 'main'] = source.slice(HUB_PREFIX.length).split('@');
  if (!REPO_PATTERN.test(repo) || !REVISION_PATTERN.test(revision)) {
    throw new Error(`Not a Hugging Face repository: ${source}`);
  }
  return { kind: 'hub', repo, revision };
}

/** Bytes per element for each safetensors data type. */
export const DTYPE_BYTES: Record<string, number> = {
  F64: 8,
  F32: 4,
  F16: 2,
  BF16: 2,
  F8_E4M3: 1,
  F8_E5M2: 1,
  I64: 8,
  I32: 4,
  I16: 2,
  I8: 1,
  U64: 8,
  U32: 4,
  U16: 2,
  U8: 1,
  BOOL: 1,
};
