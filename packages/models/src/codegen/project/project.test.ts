import { describe, expect, it } from 'vitest';
import { analyzeNetwork, type NetworkSpec } from '../../network';
import { NETWORK_LANDMARKS } from '../../network-landmarks';
import { demoFor } from '../../sim/demos';
import type { OutputKind } from '../notebook';
import { fromImport, PYTHON_WIDTH, stringAssignment, wrapPython } from '../python-format';
import { generateModel } from '../pytorch';
import type { TransformerCodePlan } from '../transformers';
import {
  checkFolderName,
  checkPackageName,
  networkProject,
  projectFolderName,
  pythonPackageName,
  sampleProjectNames,
  transformerProject,
  type GeneratedProject,
  type NetworkProjectPlan,
  type ProjectLayout,
} from './index';

function outputOf(spec: NetworkSpec): OutputKind {
  const layer = spec.layers[spec.layers.length - 1]!;
  if (layer.kind !== 'dense') return 'other';
  if (layer.activation === 'rbf') return 'distances';
  if (layer.activation === 'threshold') return 'threshold';
  if (layer.activation === 'tanh' || layer.activation === 'scaled-tanh') return 'tanh';
  return 'logits';
}

function networkPlan(
  id: string,
  layout: ProjectLayout = { kind: 'standalone' },
): NetworkProjectPlan {
  const landmark = NETWORK_LANDMARKS.find((entry) => entry.id === id)!;
  const spec = landmark.network;
  const analysis = analyzeNetwork(spec);
  const demo = demoFor(id, spec);
  const first = spec.layers[0]!;
  const last = analysis.layers[analysis.layers.length - 1]!;
  const embeddings = spec.layers.filter((layer) => layer.kind === 'embedding');
  return {
    title: landmark.name,
    folder: projectFolderName(landmark.name),
    package: pythonPackageName(landmark.name),
    layout,
    generated: generateModel(spec, { title: landmark.name }, analysis),
    inputShape: first.kind === 'input' ? first.shape : null,
    vocabularies: embeddings.map((layer) => (layer.kind === 'embedding' ? layer.vocab : 0)),
    outputs: last.output![last.output!.length - 1]!,
    output: outputOf(spec),
    training: demo.training,
    labels: demo.labels,
    reverseSource: demo.input.kind === 'sentences' && demo.input.reverseSource,
    changes: [],
    ablations: [],
    countNote: null,
    weights: { bytes: new Uint8Array([1, 2, 3]), all: true },
    sample:
      first.kind === 'input'
        ? { kind: 'tensor', bytes: new Uint8Array([4, 5]) }
        : { kind: 'sentences', texts: ['the cat sleeps .', 'le chat dort .'] },
  };
}

const CODE: TransformerCodePlan = {
  title: 'SmolLM2-135M',
  reference: 'HuggingFaceTB/SmolLM2-135M',
  revision: null,
  overrides: {},
  ablations: { skip: [], heads: {} },
  text: 'The capital of France is',
  causal: true,
  changes: [],
  ablationLines: [],
};

const paths = (project: GeneratedProject) => project.files.map((file) => file.path);

/** Every Python line fits the width, and nothing is cut short with an ellipsis. */
function expectTidyPython(project: GeneratedProject) {
  for (const file of project.files) {
    if (!file.path.endsWith('.py')) continue;
    const text = file.text ?? '';
    expect(text.endsWith('\n'), file.path).toBe(true);
    for (const line of text.split('\n')) {
      expect(line.length, `${file.path}: ${line}`).toBeLessThanOrEqual(PYTHON_WIDTH);
      expect(line, file.path).not.toMatch(/\s+$/);
    }
    expect(text, file.path).not.toContain('…');
  }
}

describe('project names', () => {
  it('makes folder and package names from model names', () => {
    expect(projectFolderName('LeNet-5')).toBe('lenet-5');
    expect(projectFolderName('Transformer (base)')).toBe('transformer-base');
    expect(projectFolderName('!!!')).toBe('model');
    expect(pythonPackageName('LeNet-5')).toBe('lenet5');
    expect(pythonPackageName('ResNet-50')).toBe('resnet50');
    expect(pythonPackageName('SmolLM2-135M')).toBe('smollm2_135m');
    expect(pythonPackageName('Mark I Perceptron')).toBe('mark_i_perceptron');
    expect(pythonPackageName('3D Net')).toBe('model_3d_net');
    // A name that would hide a module the code imports gets a suffix.
    expect(pythonPackageName('Data')).toBe('data_model');
    expect(pythonPackageName('Torch')).toBe('torch_model');
  });

  it('refuses folder names Windows or the file system cannot hold', () => {
    expect(checkFolderName('lenet-5')).toBeNull();
    expect(checkFolderName('')).not.toBeNull();
    expect(checkFolderName(' padded')).not.toBeNull();
    expect(checkFolderName('a/b')).not.toBeNull();
    expect(checkFolderName('what?')).not.toBeNull();
    expect(checkFolderName('ends.')).not.toBeNull();
    expect(checkFolderName('CON')).not.toBeNull();
    expect(checkFolderName('lpt1.txt')).not.toBeNull();
    expect(checkFolderName('..')).not.toBeNull();
  });

  it('refuses package names Python cannot import or that hide other modules', () => {
    expect(checkPackageName('lenet5')).toBeNull();
    expect(checkPackageName('LeNet5')).not.toBeNull();
    expect(checkPackageName('my-model')).not.toBeNull();
    expect(checkPackageName('5net')).not.toBeNull();
    expect(checkPackageName('class')).not.toBeNull();
    expect(checkPackageName('torch')).not.toBeNull();
    expect(checkPackageName('tests')).not.toBeNull();
  });

  it('names generated projects as samples of the model', () => {
    expect(sampleProjectNames('GPT-2')).toEqual({ folder: 'sample-gpt2', package: 'sample_gpt2' });
    expect(sampleProjectNames('SmolLM2-135M')).toEqual({
      folder: 'sample-smollm2-135m',
      package: 'sample_smollm2_135m',
    });
    expect(sampleProjectNames('LeNet-5', true)).toEqual({
      folder: 'sample-lenet5-edited',
      package: 'sample_lenet5',
    });
    // Names that alone would start with a digit or hide a module are fine after the prefix.
    expect(sampleProjectNames('3D Net').package).toBe('sample_3d_net');
    expect(sampleProjectNames('Torch').package).toBe('sample_torch');
    expect(sampleProjectNames('!!!')).toEqual({ folder: 'sample-model', package: 'sample_model' });
    for (const landmark of NETWORK_LANDMARKS) {
      const names = sampleProjectNames(landmark.name, true);
      expect(checkFolderName(names.folder), landmark.name).toBeNull();
      expect(checkPackageName(names.package), landmark.name).toBeNull();
    }
  });
});

describe('python layout', () => {
  it('splits a long call at its brackets, one item a line when the items do not fit', () => {
    const line = `        self.c3 = MapConv2d([${Array.from({ length: 16 }, (_, i) => `[${i}, ${i + 1}, ${i + 2}]`).join(', ')}], kernel_size=5)`;
    const wrapped = wrapPython(line).split('\n');
    expect(wrapped[0]).toBe('        self.c3 = MapConv2d(');
    expect(wrapped[1]).toBe('            [');
    expect(wrapped[2]).toBe('                [0, 1, 2],');
    expect(wrapped.at(-2)).toBe('            kernel_size=5,');
    expect(wrapped.at(-1)).toBe('        )');
    expect(wrapPython('x = f(a, b)')).toBe('x = f(a, b)');
  });

  it('puts the contents on one line when they fit there', () => {
    const line = `            nn.TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=2048, dropout=0.0, batch_first=True),`;
    expect(wrapPython(line).split('\n')).toEqual([
      '            nn.TransformerEncoderLayer(',
      '                d_model=512, nhead=8, dim_feedforward=2048, dropout=0.0, batch_first=True',
      '            ),',
    ]);
  });

  it('sorts imported names as isort does', () => {
    expect(fromImport('.config', ['WEIGHTS', 'TrainConfig', 'PAD', 'loaders'])).toBe(
      'from .config import PAD, WEIGHTS, TrainConfig, loaders',
    );
    const long = fromImport('transformers', [
      'PreTrainedTokenizerBase',
      'AutoModelForMaskedLM',
      'DataCollatorForLanguageModeling',
      'get_cosine_schedule_with_warmup',
      'PreTrainedModel',
    ]);
    expect(long.split('\n')[0]).toBe('from transformers import (');
    expect(long.split('\n')[1]).toBe('    AutoModelForMaskedLM,');
    expect(long.split('\n').at(-2)).toBe('    get_cosine_schedule_with_warmup,');
  });

  it('breaks a long string into pieces that join back to it', () => {
    const text = 'word '.repeat(60).trim();
    const assignment = stringAssignment('PROMPT', text);
    const lines = assignment.split('\n');
    expect(lines[0]).toBe('PROMPT = (');
    for (const line of lines) expect(line.length).toBeLessThanOrEqual(PYTHON_WIDTH);
    const joined = lines
      .slice(1, -1)
      .map((line) => JSON.parse(line.trim()) as string)
      .join('');
    expect(joined).toBe(text);
    expect(stringAssignment('REFERENCE', 'C:\\models\\tiny')).toBe('REFERENCE = "C:/models/tiny"');
  });
});

describe('network projects', () => {
  it('lays out a project of its own', () => {
    const project = networkProject(networkPlan('lenet-5'));
    expect(paths(project)).toEqual(
      expect.arrayContaining([
        'pyproject.toml',
        '.gitignore',
        'README.md',
        'src/lenet5/__init__.py',
        'src/lenet5/config.py',
        'src/lenet5/labels.py',
        'src/lenet5/layers.py',
        'src/lenet5/model.py',
        'src/lenet5/weights.py',
        'src/lenet5/data.py',
        'src/lenet5/runs.py',
        'src/lenet5/train.py',
        'src/lenet5/predict.py',
        'tests/test_model.py',
        'weights/lenet5.safetensors',
        'samples/lenet5-input.npy',
      ]),
    );
    expect(project.open).toBe('README.md');
    expect(project.packageDir).toBe('src/lenet5');
    const pyproject = project.files.find((file) => file.path === 'pyproject.toml')!.text!;
    expect(pyproject).toContain('name = "lenet-5"');
    expect(pyproject).toContain('lenet-5-train = "lenet5.train:main"');
    expect(pyproject).toContain('"torchvision>=0.17"');
    expect(pyproject).toContain('line-length = 100');
    const readme = project.files.find((file) => file.path === 'README.md')!.text!;
    expect(readme).toContain('python -m lenet5.train');
    expect(readme).toContain('pip install -e ".[dev]"');
    // The weights and the sample are written as they were given.
    expect(project.files.find((file) => file.path.endsWith('.safetensors'))!.bytes).toEqual(
      new Uint8Array([1, 2, 3]),
    );
  });

  it('adds a package to an existing project without touching its files', () => {
    const project = networkProject(networkPlan('lenet-5', { kind: 'package', sourceDir: 'src' }));
    expect(paths(project)).not.toContain('pyproject.toml');
    expect(paths(project)).not.toContain('.gitignore');
    expect(paths(project)).not.toContain('README.md');
    expect(paths(project)).toContain('src/lenet5/README.md');
    expect(paths(project)).toContain('tests/test_lenet5_model.py');
    expect(project.open).toBe('src/lenet5/README.md');
    expect(project.commands[0]!.command).toContain('pip install "torch>=2.2"');
    const atRoot = networkProject(networkPlan('lenet-5', { kind: 'package', sourceDir: '' }));
    expect(paths(atRoot)).toContain('lenet5/model.py');
    expect(atRoot.packageDir).toBe('lenet5');
  });

  it('leaves the README out when asked, and opens the model code instead', () => {
    const project = networkProject({ ...networkPlan('lenet-5'), readme: false });
    expect(paths(project).filter((path) => path.endsWith('README.md'))).toEqual([]);
    expect(project.open).toBe('src/lenet5/model.py');
    const pyproject = project.files.find((file) => file.path === 'pyproject.toml')!.text!;
    expect(pyproject).not.toContain('readme');
    expect(pyproject).toContain('description = "LeNet-5, written by TrainLoss"\nrequires-python');
    const withReadme = networkProject(networkPlan('lenet-5'));
    expect(withReadme.files.find((file) => file.path === 'pyproject.toml')!.text).toContain(
      'readme = "README.md"\nrequires-python',
    );
    const added = networkProject({
      ...networkPlan('lenet-5', { kind: 'package', sourceDir: 'src' }),
      readme: false,
    });
    expect(paths(added).filter((path) => path.endsWith('README.md'))).toEqual([]);
    expect(added.open).toBe('src/lenet5/model.py');
  });

  it('adds a notebook that reads the project’s weights and sample input', () => {
    const plain = networkProject(networkPlan('lenet-5'));
    expect(paths(plain).filter((path) => path.startsWith('notebooks/'))).toEqual([]);
    const project = networkProject({ ...networkPlan('lenet-5'), notebook: { tokens: null } });
    expect(paths(project)).toEqual([...paths(plain), 'notebooks/lenet5.ipynb']);
    const notebook = JSON.parse(
      project.files.find((file) => file.path === 'notebooks/lenet5.ipynb')!.text!,
    ) as { cells: { cell_type: string; source: string[] }[] };
    const sources = notebook.cells.map((entry) => entry.source.join(''));
    expect(
      sources.some((source) => source.includes('load_file("../weights/lenet5.safetensors")')),
    ).toBe(true);
    expect(
      sources.some((source) => source.includes('np.load("../samples/lenet5-input.npy")')),
    ).toBe(true);
    expect(sources[0]).toContain('holds its own copy of the code');
    expect(sources.join('\n')).not.toContain('from TrainLoss');
    const pyproject = project.files.find((file) => file.path === 'pyproject.toml')!.text!;
    expect(pyproject).toContain('dev = ["pytest>=8", "ruff>=0.6", "ipykernel>=6"]');
    const readme = project.files.find((file) => file.path === 'README.md')!.text!;
    expect(readme).toContain('## Notebook');
    expect(readme).toContain('notebooks/lenet5.ipynb');
    // Added to an existing project, the kernel is installed with the package's needs.
    const added = networkProject({
      ...networkPlan('lenet-5', { kind: 'package', sourceDir: 'src' }),
      notebook: { tokens: null },
    });
    expect(paths(added)).toContain('notebooks/lenet5.ipynb');
    expect(added.commands.map((entry) => entry.command)).toContain('pip install "ipykernel>=6"');
  });

  it('writes tidy Python for every landmark network', () => {
    for (const landmark of NETWORK_LANDMARKS) {
      const project = networkProject(networkPlan(landmark.id));
      expectTidyPython(project);
      const model = project.files.find((file) => file.path.endsWith('/model.py'))!.text!;
      expect(model, landmark.id).toContain(`def build_model(`);
    }
  });

  it('trains threshold units with the perceptron rule and translators on sentence pairs', () => {
    const perceptron = networkProject(networkPlan('mark-i-perceptron'));
    expect(perceptron.files.find((file) => file.path.endsWith('train.py'))!.text).toContain(
      'perceptron_epoch',
    );
    const seq2seq = networkProject(networkPlan('seq2seq'));
    expect(paths(seq2seq)).toContain('samples/pairs.tsv');
    const data = seq2seq.files.find((file) => file.path.endsWith('data.py'))!.text!;
    expect(data).toContain('def target_ids');
    const config = seq2seq.files.find((file) => file.path.endsWith('config.py'))!.text!;
    expect(config).toContain('REVERSE_SOURCE = True');
  });
});

describe('transformer projects', () => {
  const layout: ProjectLayout = { kind: 'standalone' };

  it('loads a checkpoint as the app ran it, with a script to continue text', () => {
    const project = transformerProject({
      folder: 'smollm2',
      package: 'smollm2',
      layout,
      code: CODE,
    });
    expect(paths(project)).toEqual(
      expect.arrayContaining([
        'src/smollm2/model.py',
        'src/smollm2/ablations.py',
        'src/smollm2/train.py',
        'src/smollm2/generate.py',
        'samples/train.txt',
        'tests/test_project.py',
      ]),
    );
    expect(paths(project)).not.toContain('src/smollm2/adapt.py');
    expect(project.open).toBe('README.md');
    expectTidyPython(project);
    const bare = transformerProject({
      folder: 'smollm2',
      package: 'smollm2',
      layout,
      code: CODE,
      readme: false,
    });
    expect(paths(bare)).toEqual(paths(project).filter((path) => path !== 'README.md'));
    expect(bare.open).toBe('src/smollm2/model.py');
  });

  it('adds a notebook that trains on the project’s sample text', () => {
    const project = transformerProject({
      folder: 'smollm2',
      package: 'smollm2',
      layout,
      code: CODE,
      notebook: true,
    });
    const notebook = project.files.find((file) => file.path === 'notebooks/smollm2.ipynb')!.text!;
    expect(notebook).toContain('open(\\"../samples/train.txt\\"');
    expect(notebook).toContain('## Running the sample text');
    expect(notebook).not.toContain('from TrainLoss');
    expect(project.files.find((file) => file.path === 'README.md')!.text).toContain(
      'trains on `samples/train.txt`',
    );
  });

  it('carries edits over with the engine’s own code, and embeds with encoders', () => {
    const project = transformerProject({
      folder: 'bert',
      package: 'bert',
      layout,
      code: {
        ...CODE,
        title: 'BERT',
        causal: false,
        overrides: { num_hidden_layers: 6 },
        ablations: { skip: [2], heads: { '0': [3, 1] } },
        changes: ['6 layers'],
        ablationLines: ['Layer 3 skipped'],
      },
    });
    expect(paths(project)).toContain('src/bert/adapt.py');
    expect(paths(project)).toContain('src/bert/embed.py');
    const config = project.files.find((file) => file.path.endsWith('config.py'))!.text!;
    expect(config).toContain('SKIP_LAYERS: list[int] = [2]');
    expect(config).toContain('SILENCED_HEADS: dict[int, list[int]] = {0: [1, 3]}');
    expect(project.files.find((file) => file.path.endsWith('train.py'))!.text).toContain(
      'DataCollatorForLanguageModeling',
    );
    expectTidyPython({
      ...project,
      files: project.files.filter((file) => !file.path.endsWith('adapt.py')),
    });
  });
});
