import { analyzeNetwork, NETWORK_LANDMARKS, type NetworkSpec } from '../src';
import { generateModel } from '../src/codegen/pytorch';
import { npyBytes, safetensorsBytes, type NamedTensor } from '../src/codegen/files';
import { tensor } from '../src/sim/ops';
import { networkParameters } from '../src/sim/parameters';
import { NO_ABLATIONS, runNetwork, type Ablations, type PassInput } from '../src/sim/run';
import { NetworkWeights } from '../src/sim/weights';

/**
 * Small networks covering every layer kind, and the files the Python test needs to check
 * that generated PyTorch code computes what the app computes.
 */

interface Case {
  id: string;
  title: string;
  spec: NetworkSpec;
  ablations?: Ablations;
}

const landmark = (id: string) => NETWORK_LANDMARKS.find((model) => model.id === id)!.network;

export const CASES: Case[] = [
  { id: 'lenet_5', title: 'LeNet-5', spec: landmark('lenet-5') },
  { id: 'lenet_1989', title: 'LeNet (1989)', spec: landmark('lenet-1989') },
  { id: 'nettalk', title: 'NETtalk', spec: landmark('nettalk') },
  {
    id: 'lenet_5_ablated',
    title: 'LeNet-5 ablated',
    spec: landmark('lenet-5'),
    ablations: { skipped: [], silenced: { C3: [2, 5], Output: [3] } },
  },
  {
    id: 'mini_perceptron',
    title: 'Mini perceptron',
    spec: {
      layers: [
        { kind: 'input', name: 'Sensory units', shape: [1, 6, 6], description: '' },
        {
          kind: 'dense',
          name: 'Association units',
          units: 20,
          bias: false,
          fixed: true,
          activation: 'threshold',
        },
        { kind: 'dense', name: 'Response units', units: 3, bias: false, activation: 'threshold' },
      ],
    },
  },
  {
    id: 'mini_alexnet',
    title: 'Mini AlexNet',
    spec: {
      layers: [
        { kind: 'input', name: 'Image', shape: [3, 35, 35], description: '' },
        {
          kind: 'conv',
          name: 'conv1',
          filters: 8,
          kernel: 5,
          stride: 2,
          padding: 2,
          activation: 'relu',
        },
        { kind: 'norm', name: 'norm1', op: 'local-response' },
        { kind: 'pool', name: 'pool1', op: 'max', size: 3, stride: 2 },
        {
          kind: 'conv',
          name: 'conv2',
          filters: 16,
          kernel: 3,
          padding: 1,
          groups: 2,
          activation: 'relu',
        },
        { kind: 'pool', name: 'pool2', op: 'average', size: 2, padding: 1 },
        { kind: 'dense', name: 'fc6', units: 32, activation: 'relu' },
        { kind: 'dense', name: 'fc8', units: 10, activation: 'softmax' },
      ],
    },
  },
  {
    id: 'mini_resnet',
    title: 'Mini ResNet',
    spec: {
      layers: [
        { kind: 'input', name: 'Image', shape: [3, 16, 16], description: '' },
        { kind: 'conv', name: 'conv1', filters: 8, kernel: 3, padding: 1, bias: 'none' },
        { kind: 'norm', name: 'bn1', op: 'batch', activation: 'relu' },
        { kind: 'pool', name: 'pool1', op: 'max', size: 3, stride: 2, padding: 1 },
        { kind: 'residual', name: 'conv2_x', blocks: 2, width: 4, expansion: 4, stride: 1 },
        { kind: 'residual', name: 'conv3_x', blocks: 2, width: 8, expansion: 2, stride: 2 },
        { kind: 'global-pool', name: 'pool5' },
        { kind: 'dense', name: 'fc', units: 10, activation: 'softmax' },
      ],
    },
    ablations: { skipped: ['conv2_x#2'], silenced: { 'conv3_x#2': [1, 4] } },
  },
  {
    id: 'mini_seq2seq',
    title: 'Mini sequence to sequence',
    spec: {
      layers: [
        { kind: 'embedding', name: 'Source embedding', vocab: 50, width: 12 },
        { kind: 'recurrent', name: 'Encoder LSTM', cell: 'lstm', units: 16, layers: 2 },
        { kind: 'embedding', name: 'Target embedding', vocab: 40, width: 12 },
        {
          kind: 'recurrent',
          name: 'Decoder LSTM',
          cell: 'lstm',
          units: 16,
          layers: 2,
          state: 'Encoder LSTM',
        },
        { kind: 'dense', name: 'Softmax', units: 40, activation: 'softmax' },
      ],
    },
  },
  {
    id: 'mini_gru',
    title: 'Mini GRU tagger',
    spec: {
      layers: [
        { kind: 'embedding', name: 'Words', vocab: 30, width: 8 },
        { kind: 'recurrent', name: 'GRU', cell: 'gru', units: 8, layers: 1 },
        { kind: 'norm', name: 'Norm', op: 'layer' },
        { kind: 'dense', name: 'Tags', units: 5, activation: 'softmax' },
      ],
    },
    ablations: { skipped: [], silenced: { 'GRU#1': [0, 3] } },
  },
  {
    id: 'mini_transformer',
    title: 'Mini Transformer',
    spec: {
      layers: [
        {
          kind: 'embedding',
          name: 'Source embedding',
          vocab: 60,
          width: 16,
          positions: { kind: 'sinusoidal' },
        },
        {
          kind: 'transformer',
          name: 'Encoder',
          role: 'encoder',
          layers: 2,
          heads: 4,
          ffn: 32,
          norm: 'post',
        },
        {
          kind: 'embedding',
          name: 'Target embedding',
          vocab: 60,
          width: 16,
          shares: 'Source embedding',
          positions: { kind: 'sinusoidal' },
        },
        {
          kind: 'transformer',
          name: 'Decoder',
          role: 'decoder',
          layers: 2,
          heads: 4,
          ffn: 32,
          attends: 'Encoder',
          norm: 'post',
        },
        {
          kind: 'dense',
          name: 'Output',
          units: 60,
          bias: false,
          shares: 'Source embedding',
          activation: 'softmax',
        },
      ],
    },
    ablations: { skipped: ['Decoder#2'], silenced: { 'Encoder#1': [1, 2] } },
  },
  {
    id: 'mini_decoder',
    title: 'Mini decoder-only model',
    spec: {
      layers: [
        {
          kind: 'embedding',
          name: 'Tokens',
          vocab: 40,
          width: 16,
          positions: { kind: 'learned', length: 16 },
        },
        {
          kind: 'transformer',
          name: 'Blocks',
          role: 'decoder',
          layers: 2,
          heads: 2,
          ffn: 64,
          norm: 'pre',
        },
        { kind: 'dense', name: 'Head', units: 40, shares: 'Tokens', activation: 'softmax' },
      ],
    },
  },
];

function inputFor(spec: NetworkSpec): PassInput {
  const first = spec.layers[0]!;
  if (first.kind === 'input') {
    const values = tensor(first.shape.slice());
    for (let i = 0; i < values.data.length; i += 1) {
      values.data[i] =
        first.description === '' &&
        spec.layers[1]?.kind === 'dense' &&
        (spec.layers[1] as { fixed?: boolean }).fixed
          ? (i * 7) % 3 === 0
            ? 1
            : 0
          : Math.sin(i * 0.37) * 0.9;
    }
    return { kind: 'tensor', tensor: values };
  }
  const embeddings = spec.layers.filter((layer) => layer.kind === 'embedding');
  return {
    kind: 'tokens',
    sequences: embeddings.map((_, index) => {
      const ids = index === 0 ? [5, 9, 3, 17, 8] : [1, 7, 12, 4];
      return { ids, labels: ids.map(String) };
    }),
  };
}

/** Every fixture file by name, for writing or comparing. */
export function fixtureFiles(): Map<string, Uint8Array | string> {
  const files = new Map<string, Uint8Array | string>();
  const manifest: Record<string, unknown> = {};
  for (const item of CASES) {
    const analysis = analyzeNetwork(item.spec);
    const parameters = networkParameters(item.spec, analysis);
    const weights = new NetworkWeights(parameters);
    const input = inputFor(item.spec);
    const ablations = item.ablations ?? NO_ABLATIONS;
    const steps = runNetwork(item.spec, weights, input, { ablations }, analysis);
    const output = steps[steps.length - 1]!.output;
    const generated = generateModel(item.spec, { title: item.title, ablations }, analysis);
    const tensors = new Map<string, NamedTensor>(
      parameters.map((parameter) => [
        parameter.key,
        { shape: parameter.shape, values: weights.values(parameter.key) },
      ]),
    );
    files.set(`${item.id}.py`, generated.code);
    files.set(`${item.id}.safetensors`, safetensorsBytes(tensors));
    files.set(`${item.id}.expected.npy`, npyBytes(output.shape, output.data));
    if (input.kind === 'tensor') {
      files.set(`${item.id}.input.npy`, npyBytes(input.tensor.shape, input.tensor.data));
    }
    const last = item.spec.layers[item.spec.layers.length - 1]!;
    manifest[item.id] = {
      className: generated.className,
      parameters: generated.parameters,
      batchNorm: item.spec.layers.some(
        (layer) => layer.kind === 'residual' || (layer.kind === 'norm' && layer.op === 'batch'),
      ),
      activation: 'activation' in last ? (last.activation ?? null) : null,
      tokens: input.kind === 'tokens' ? input.sequences.map((sequence) => sequence.ids) : null,
      ablationCode: generated.ablationCode,
    };
  }
  files.set('manifest.json', `${JSON.stringify(manifest, null, 2)}\n`);
  return files;
}
