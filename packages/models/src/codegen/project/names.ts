/** Names for a generated project's folder, its distribution and its Python package. */

/** A folder name from a model's name: "LeNet-5" becomes lenet-5. */
export function projectFolderName(title: string): string {
  return (
    title
      .normalize('NFKD')
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'model'
  );
}

/** The name pip knows a project by: a folder name made safe, such as my-model. */
export function distributionName(folder: string): string {
  return projectFolderName(folder);
}

const PYTHON_KEYWORDS = new Set(
  (
    'False None True and as assert async await break class continue def del elif else ' +
    'except finally for from global if import in is lambda nonlocal not or pass raise ' +
    'return try while with yield match case type'
  ).split(' '),
);

/**
 * Names a package cannot take: modules the generated code imports, which it would hide,
 * and folders the project itself uses (src, tests, weights, samples, runs).
 */
const TAKEN_NAMES = new Set([
  'argparse',
  'config',
  'copy',
  'data',
  'dataclasses',
  'json',
  'math',
  'model',
  'numpy',
  'os',
  'pathlib',
  'random',
  're',
  'runs',
  'safetensors',
  'samples',
  'setup',
  'src',
  'sys',
  'test',
  'tests',
  'time',
  'tokenizers',
  'torch',
  'torchvision',
  'transformers',
  'typing',
  'weights',
  'zlib',
]);

/** The words of a model's name as one identifier: "LeNet-5" gives lenet5, "SmolLM2-135M" smollm2_135m. */
function nameStem(title: string): string {
  const words = title
    .normalize('NFKD')
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
  // A name and a number join without a separator, as in lenet5 and resnet50.
  return words.length === 2 && /^\d+$/.test(words[1]!) ? words.join('') : words.join('_');
}

/** A package name from a model's name: "LeNet-5" becomes lenet5, "SmolLM2-135M" smollm2_135m. */
export function pythonPackageName(title: string): string {
  let name = nameStem(title) || 'model';
  if (/^\d/.test(name)) name = `model_${name}`;
  return checkPackageName(name) ? `${name}_model` : name;
}

/**
 * The folder and package a project generated from a model starts with. Both begin with
 * sample, as the project is a sample built from the model: GPT-2 gives the folder
 * sample-gpt2 and the package sample_gpt2, and an edited GPT-2 the folder sample-gpt2-edited.
 */
export function sampleProjectNames(
  title: string,
  edited = false,
): { folder: string; package: string } {
  const stem = nameStem(title) || 'model';
  return {
    folder: `sample-${stem.replace(/_/g, '-')}${edited ? '-edited' : ''}`,
    package: `sample_${stem}`,
  };
}

const WINDOWS_RESERVED = /^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$/i;

/** Why `name` cannot name a folder, or null when it can. */
export function checkFolderName(name: string): string | null {
  if (!name.trim()) return 'Give the folder a name.';
  if (name !== name.trim()) return 'The name cannot start or end with a space.';
  // eslint-disable-next-line no-control-regex
  if (/[<>:"/\\|?*\u0000-\u001f]/.test(name)) return 'The name cannot hold < > : " / \\ | ? or *.';
  if (name === '.' || name === '..') return 'Give the folder a name.';
  if (name.endsWith('.')) return 'The name cannot end with a dot.';
  if (WINDOWS_RESERVED.test(name)) return `${name} is a name Windows keeps for itself.`;
  if (name.length > 100) return 'Use a name of at most 100 characters.';
  return null;
}

/** Why `name` cannot name a Python package, or null when it can. */
export function checkPackageName(name: string): string | null {
  if (!name) return 'Give the package a name.';
  if (!/^[a-z_][a-z0-9_]*$/.test(name))
    return 'Use lowercase letters, digits and underscores, starting with a letter.';
  if (PYTHON_KEYWORDS.has(name)) return `${name} is a Python keyword.`;
  if (TAKEN_NAMES.has(name)) return `${name} would hide a module the code imports.`;
  return null;
}
