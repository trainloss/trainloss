import { countParameters, isRecognizedModelType, specFromConfig } from '@trainloss/models';
import type { ModelFile } from './models';

/** Which files of a model's folder or repository matter to TrainLoss and Transformers. */

/** Files besides the weights that the model views, Transformers and a reader need. */
const SUPPORTING = [
  /^config\.json$/,
  /^generation_config\.json$/,
  /^(preprocessor|processor)_config\.json$/,
  /^tokenizer(_config)?\.json$/,
  /^(special_tokens_map|added_tokens)\.json$/,
  /^vocab\.(json|txt)$/,
  /^merges\.txt$/,
  /^chat_template\.(json|jinja)$/,
  /\.(model|tiktoken)$/,
  /^(README\.md|LICENSE(\.\w+)?|NOTICE(\.\w+)?)$/i,
];

/**
 * The forms Transformers loads weights from, the ones it prefers first. Each is one file, or
 * numbered parts listed in an index.
 */
const FORMS = [
  {
    kind: 'safetensors',
    any: /\.safetensors$/,
    single: 'model.safetensors',
    part: /^model-\d+-of-\d+\.safetensors$/,
    index: 'model.safetensors.index.json',
  },
  {
    kind: 'pytorch',
    any: /^pytorch_model.*\.bin$/,
    single: 'pytorch_model.bin',
    part: /^pytorch_model-\d+-of-\d+\.bin$/,
    index: 'pytorch_model.bin.index.json',
  },
] as const;

/** The weights at the top of a repository, in the form Transformers would load. */
export function weightFiles<T extends ModelFile>(
  files: readonly T[],
): { kind: 'safetensors' | 'pytorch'; files: T[] } | null {
  const top = files.filter((file) => !file.name.includes('/'));
  for (const { kind, any, single, part, index } of FORMS) {
    const all = top.filter((file) => any.test(file.name));
    if (!all.length) continue;
    const whole = all.filter((file) => file.name === single);
    const parts = all.filter((file) => part.test(file.name));
    const listed = top.filter((file) => file.name === index);
    if (whole.length) return { kind, files: whole };
    if (parts.length && listed.length) return { kind, files: [...parts, ...listed] };
    return { kind, files: all };
  }
  return null;
}

/** The size of a model's weights in bytes, or 0 when it has none. */
export function weightSize(files: readonly ModelFile[]): number {
  return weightFiles(files)?.files.reduce((sum, file) => sum + file.size, 0) ?? 0;
}

/**
 * What downloading a model fetches: its weights, configuration and tokenizer. Copies of the
 * same weights in other formats and precisions stay on the Hub. Empty when TrainLoss could
 * not use the model: it has no weights it reads, or no config.json that describes them.
 */
export function modelFiles<T extends ModelFile>(files: readonly T[]): T[] {
  const weights = weightFiles(files);
  if (!weights || !files.some((file) => file.name === 'config.json')) return [];
  return files.filter(
    (file) =>
      weights.files.includes(file) ||
      (!file.name.includes('/') && SUPPORTING.some((pattern) => pattern.test(file.name))),
  );
}

/**
 * How many parameters a model has: what its configuration comes to, for an architecture
 * TrainLoss knows, and otherwise what its files hold. Files can hold more than parameters,
 * such as GPT-2's attention masks, and PyTorch files do not say what they hold.
 */
export function parametersOf(
  config: Record<string, unknown> | null,
  stored: number | null,
): number | null {
  const type = config?.['model_type'];
  if (!config || typeof type !== 'string' || !isRecognizedModelType(type)) return stored;
  try {
    return countParameters(specFromConfig(config)).total;
  } catch {
    return stored;
  }
}
