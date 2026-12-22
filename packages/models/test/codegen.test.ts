import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { analyzeNetwork, NETWORK_LANDMARKS } from '../src';
import { npyBytes, readSafetensors, safetensorsBytes } from '../src/codegen/files';
import { ADAPT_SOURCE } from '../src/codegen/adapt-source';
import { notebookJson, type NotebookPlan } from '../src/codegen/notebook';
import { className, generateModel } from '../src/codegen/pytorch';
import { transformerCode, transformerNotebookJson } from '../src/codegen/transformers';
import { networkParameters, pytorchParameterCount } from '../src/sim/parameters';
import { fixtureFiles } from './generated-fixtures';

/** Where the Python test reads the generated models and their expected outputs. */
const FIXTURES = join(__dirname, '../../../python/tests/fixtures/generated');

describe('generateModel', () => {
  it('names classes after the model', () => {
    expect(className('LeNet-5')).toBe('LeNet5');
    expect(className('Mark I Perceptron')).toBe('MarkIPerceptron');
    expect(className('VGG-16')).toBe('VGG16');
  });

  it('counts the same parameters as the layer analysis, except for LSTM biases', () => {
    for (const model of NETWORK_LANDMARKS) {
      const analysis = analyzeNetwork(model.network);
      const generated = generateModel(model.network, { title: model.name }, analysis);
      const lstmBiases = model.network.layers.reduce(
        (sum, layer) => sum + (layer.kind === 'recurrent' ? 4 * layer.units * layer.layers : 0),
        0,
      );
      expect(generated.parameters, model.id).toBe(analysis.total + lstmBiases);
      expect(pytorchParameterCount(networkParameters(model.network))).toBe(generated.parameters);
    }
  });

  it('writes LeNet-5 with its partial connections and RBF output', () => {
    const lenet = NETWORK_LANDMARKS.find((model) => model.id === 'lenet-5')!;
    const { code } = generateModel(lenet.network, { title: lenet.name });
    // C3's sixteen map lists are too long for one line, so they are written one a line.
    expect(code).toContain('self.c3 = MapConv2d(\n            [\n                [0, 1, 2],\n');
    for (const line of code.split('\n')) expect(line.length).toBeLessThanOrEqual(100);
    expect(code).toContain('self.s2 = Subsample(6, 2)');
    expect(code).toContain('self.output = RBFOutput(84, 10)');
    expect(code).toContain('x = torch.flatten(x, 1)');
    expect(code).not.toContain('class Bottleneck');
  });

  it('writes ablations into the code', () => {
    const lenet = NETWORK_LANDMARKS.find((model) => model.id === 'lenet-5')!;
    const { code } = generateModel(lenet.network, {
      title: lenet.name,
      ablations: { skipped: ['S4'], silenced: { C1: [0] } },
    });
    expect(code).toContain('x = silence(x, [0], axis=1)  # ablation');
    expect(code).toContain('# S4 is skipped (ablation)');
  });

  it('builds a notebook that checks the count and runs the app input', () => {
    const lenet = NETWORK_LANDMARKS.find((model) => model.id === 'lenet-5')!;
    const generated = generateModel(lenet.network, { title: lenet.name });
    const notebook = JSON.parse(
      notebookJson({
        title: 'LeNet-5',
        generated,
        changes: ['C1 has 8 filters instead of 6'],
        ablations: [],
        weightsFile: 'lenet-5.safetensors',
        allWeights: true,
        inputFile: 'lenet-5-input.npy',
        tokens: null,
        labels: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
        output: 'distances',
        training: { kind: 'mnist', size: 32, padding: 6, low: -0.1, high: 1.175 },
        inputShape: [1, 32, 32],
        vocabularies: [],
        outputs: 10,
        countNote: null,
      }),
    ) as { nbformat: number; cells: { cell_type: string; source: string[] }[] };
    expect(notebook.nbformat).toBe(4);
    const text = notebook.cells.map((cell) => cell.source.join('')).join('\n');
    expect(text).toContain('assert count == 60840');
    expect(text).toContain('load_file("lenet-5.safetensors")');
    // Only trained values: the averages of a batch norm are not in the file.
    expect(text).toContain('for name, _ in model.named_parameters() if name not in state');
    expect(text).toContain('C1 has 8 filters instead of 6');
    expect(text).toContain('F.cross_entropy(-out, labels)');
  });

  it('trains on stand-in examples when the reader has to bring the data', () => {
    const train = (id: string, more: Partial<NotebookPlan>) => {
      const model = NETWORK_LANDMARKS.find((entry) => entry.id === id)!;
      const notebook = JSON.parse(
        notebookJson({
          title: model.name,
          generated: generateModel(model.network, { title: model.name }),
          changes: [],
          ablations: [],
          weightsFile: null,
          allWeights: false,
          inputFile: null,
          tokens: null,
          labels: null,
          output: 'logits',
          training: { kind: 'custom' },
          inputShape: null,
          vocabularies: [],
          outputs: 26,
          countNote: null,
          ...more,
        }),
      ) as { cells: { source: string[] }[] };
      return notebook.cells.map((cell) => cell.source.join('')).join('\n');
    };
    const letters = train('nettalk', { inputShape: [203] });
    expect(letters).toContain('inputs = torch.randn(64, 203)\nlabels = torch.randint(26, (64,))');
    expect(letters).not.toContain('the answer after the last word');
    const words = train('seq2seq', { vocabularies: [160000] });
    expect(words).toContain('inputs = torch.randint(160000, (64, 12))');
    expect(words).toContain('the answer after the last word');
  });
});

describe('files', () => {
  it('round-trips safetensors', () => {
    const tensors = new Map([
      ['b.weight', { shape: [2, 3], values: Float32Array.from([1, 2, 3, 4, 5, 6]) }],
      ['a.bias', { shape: [2], values: Float32Array.from([-1, 0.5]) }],
    ]);
    const read = readSafetensors(safetensorsBytes(tensors).buffer as ArrayBuffer);
    expect([...read.keys()]).toEqual(['a.bias', 'b.weight']);
    expect([...read.get('b.weight')!.values]).toEqual([1, 2, 3, 4, 5, 6]);
    expect(read.get('a.bias')!.shape).toEqual([2]);
  });

  it('writes a NumPy header padded to 64 bytes', () => {
    const bytes = npyBytes([2, 2], Float32Array.from([1, 2, 3, 4]));
    const length = new DataView(bytes.buffer).getUint16(8, true);
    const header = new TextDecoder().decode(bytes.subarray(10, 10 + length));
    expect(header).toContain("'shape': (2, 2)");
    expect(header.endsWith('\n')).toBe(true);
    expect((10 + length) % 64).toBe(0);
    expect(bytes.length).toBe(10 + length + 16);
  });
});

describe('Python fixtures', () => {
  // Regenerate with UPDATE_GENERATED=1 after changing the generator or the simulator.
  it('match the generator and the simulator', () => {
    const files = fixtureFiles();
    if (process.env['UPDATE_GENERATED']) {
      mkdirSync(FIXTURES, { recursive: true });
      for (const [name, content] of files) writeFileSync(join(FIXTURES, name), content);
    }
    for (const [name, content] of files) {
      const disk = readFileSync(join(FIXTURES, name));
      const expected = typeof content === 'string' ? Buffer.from(content) : Buffer.from(content);
      expect(disk.equals(expected), name).toBe(true);
    }
  });
});

describe('transformer code', () => {
  it('carries the engine’s weight carry-over, unchanged', () => {
    const engine = readFileSync(
      join(__dirname, '..', '..', '..', 'python', 'src', 'trainloss_engine', 'adapt.py'),
      'utf8',
    ).replace(/\r\n/g, '\n');
    // Run `pnpm --filter @trainloss/models sync:adapt` after changing adapt.py.
    expect(ADAPT_SOURCE).toBe(engine);
  });

  it('loads the checkpoint, or an edited copy started from its weights, and ablates it', () => {
    const plan = {
      title: 'GPT-2',
      reference: 'openai-community/gpt2',
      revision: null,
      overrides: { n_layer: 4, tie_word_embeddings: false },
      ablations: { skip: [2], heads: { '1': [0, 3] } },
      text: 'The capital of France is',
      causal: true,
      changes: ['Layers: 4 instead of 12'],
      ablationLines: ['Layer 3 is skipped'],
    };
    const code = transformerCode(plan);
    expect(code).toContain('config.n_layer = 4');
    expect(code).toContain('config.tie_word_embeddings = False');
    expect(code).toContain(
      'AutoModelForCausalLM.from_config(config, attn_implementation="eager", dtype=trained.dtype)',
    );
    expect(code).toContain('report = adapt_weights(');
    expect(code).toContain('def adapt_weights(');
    expect(code).not.toContain('from __future__');
    // find_layers is defined once, with the carry-over, and used by the ablations too.
    expect(code.split('def find_layers(').length).toBe(2);
    expect(code.indexOf('def find_layers(')).toBeLessThan(code.indexOf('report = adapt_weights('));
    expect(code).toContain('for index in [2]:');
    expect(code).toContain('for index, heads in {1: [0, 3]}.items():');
    const untouched = transformerCode({
      ...plan,
      overrides: {},
      ablations: { skip: [], heads: {} },
    });
    expect(untouched).toContain(
      'AutoModelForCausalLM.from_pretrained(REFERENCE, attn_implementation="eager")',
    );
    expect(untouched).not.toContain('def skip_layer');
    expect(untouched).not.toContain('adapt_weights');
    const ablatedOnly = transformerCode({ ...plan, overrides: {} });
    expect(ablatedOnly.split('def find_layers(').length).toBe(2);
    const notebook = JSON.parse(transformerNotebookJson(plan)) as {
      nbformat: number;
      cells: { source: string[] }[];
    };
    expect(notebook.nbformat).toBe(4);
    expect(notebook.cells.map((entry) => entry.source.join('')).join('\n')).toContain(
      'Layers: 4 instead of 12',
    );
  });
});
