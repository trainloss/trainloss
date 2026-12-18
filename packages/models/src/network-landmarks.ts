import type { ConvLayer, NetworkLayer, NetworkSpec } from './network';

/**
 * Networks that came before the transformer language models in `landmarks.ts`, built
 * from the layer sizes their papers give. None has weights on the Hugging Face Hub in
 * its original form, so TrainLoss draws them from these descriptions alone.
 */
export interface NetworkLandmark {
  /** Short identifier used in the model source, such as `lenet-5`. */
  id: string;
  name: string;
  organization: string;
  released: number;
  source: { title: string; url: string };
  trainingData: string;
  /** What one example is and what the network gives back. */
  input: string;
  output: string;
  /** The parameter count as the source states it, when it differs from the layer count. */
  reported: string | null;
  note: string | null;
  network: NetworkSpec;
}

/** VGG's 3×3 convolutions with one pixel of padding. */
function vggConv(name: string, filters: number, group: string): ConvLayer {
  return { kind: 'conv', name, filters, kernel: 3, padding: 1, activation: 'relu', group };
}

function vggBlock(block: number, filters: number, convolutions: number): NetworkLayer[] {
  const group = `Block ${block}`;
  return [
    ...Array.from({ length: convolutions }, (_, index) =>
      vggConv(`conv${block}_${index + 1}`, filters, group),
    ),
    { kind: 'pool', name: `pool${block}`, op: 'max', size: 2, group },
  ];
}

export const NETWORK_LANDMARKS: readonly NetworkLandmark[] = [
  {
    id: 'mark-i-perceptron',
    name: 'Mark I Perceptron',
    organization: 'Cornell Aeronautical Laboratory',
    released: 1958,
    source: {
      title: "Mark I Perceptron Operators' Manual",
      url: 'https://apps.dtic.mil/sti/tr/pdf/AD0236965.pdf',
    },
    trainingData: 'Printed shapes and letters seen through a camera of 20 × 20 photocells',
    input: '20 × 20 photocell image',
    output: '8 response units',
    reported: null,
    note: 'A machine rather than a program: potentiometers held the trained weights and electric motors turned them during learning. The unit counts are those of the machine described in its 1960 operators’ manual; other versions of the machine used other counts.',
    network: {
      layers: [
        {
          kind: 'input',
          name: 'Sensory units',
          shape: [1, 20, 20],
          description: '400 photocells in a 20 × 20 grid',
        },
        {
          kind: 'dense',
          name: 'Association units',
          units: 512,
          bias: false,
          fixed: true,
          activation: 'threshold',
          note: 'Wired to the sensory units at random on a plugboard. Each sensory unit connects to up to 40 association units. These connections are not trained.',
        },
        {
          kind: 'dense',
          name: 'Response units',
          units: 8,
          bias: false,
          activation: 'threshold',
          note: 'The trained layer. The weight of each connection from an association unit is set by a potentiometer.',
        },
      ],
    },
  },
  {
    id: 'nettalk',
    name: 'NETtalk',
    organization: 'Johns Hopkins University and Princeton University',
    released: 1987,
    source: {
      title: 'Parallel Networks that Learn to Pronounce English Text',
      url: 'https://www.complex-systems.com/abstracts/v01_i01_a10/',
    },
    trainingData:
      'A 20,008-word subset of the Brown Corpus with phonemes and stress marked for each letter',
    input: 'A window of 7 letters',
    output: 'Phoneme features of the middle letter',
    reported: '18,629 weights',
    note: 'The paper reports 18,629 weights. The layer sizes give 18,320 connection weights and 106 biases for the hidden and output units.',
    network: {
      layers: [
        {
          kind: 'input',
          name: 'Letters',
          shape: [203],
          description: '7 letters, each one of 29 characters coded one-hot',
        },
        { kind: 'dense', name: 'Hidden', units: 80 },
        {
          kind: 'dense',
          name: 'Phonemes',
          units: 26,
          note: '21 units code the articulatory features of the phoneme and 5 code stress and syllable boundaries.',
        },
      ],
    },
  },
  {
    id: 'lenet-1989',
    name: 'LeNet (1989)',
    organization: 'AT&T Bell Laboratories',
    released: 1989,
    source: {
      title: 'Backpropagation Applied to Handwritten Zip Code Recognition',
      url: 'https://doi.org/10.1162/neco.1989.1.4.541',
    },
    trainingData: '7,291 handwritten digits from US Postal Service zip codes',
    input: '16 × 16 grayscale digit',
    output: '10 digit classes',
    reported: '9,760 parameters',
    note: 'Its convolution kernels were learned with backpropagation instead of being set by hand. The 1,256 units and 64,660 connections match the counts in the paper.',
    network: {
      layers: [
        { kind: 'input', name: 'Image', shape: [1, 16, 16], description: '16 × 16 pixels' },
        {
          kind: 'conv',
          name: 'H1',
          filters: 12,
          kernel: 5,
          stride: 2,
          padding: 2,
          bias: 'unit',
          note: 'Units share their 5 × 5 weights across a map, but each unit has its own bias.',
        },
        {
          kind: 'conv',
          name: 'H2',
          filters: 12,
          kernel: 5,
          stride: 2,
          padding: 2,
          inputsPerFilter: 8,
          bias: 'unit',
          note: 'Each map reads 8 of the 12 maps in H1.',
        },
        { kind: 'dense', name: 'H3', units: 30 },
        { kind: 'dense', name: 'Output', units: 10 },
      ],
    },
  },
  {
    id: 'lenet-5',
    name: 'LeNet-5',
    organization: 'AT&T Labs',
    released: 1998,
    source: {
      title: 'Gradient-Based Learning Applied to Document Recognition',
      url: 'https://doi.org/10.1109/5.726791',
    },
    trainingData: 'MNIST, 60,000 handwritten digits',
    input: '32 × 32 grayscale digit',
    output: '10 digit classes',
    reported: null,
    note: null,
    network: {
      layers: [
        { kind: 'input', name: 'Image', shape: [1, 32, 32], description: '32 × 32 pixels' },
        { kind: 'conv', name: 'C1', filters: 6, kernel: 5, activation: 'scaled-tanh' },
        {
          kind: 'pool',
          name: 'S2',
          op: 'subsample',
          size: 2,
          activation: 'scaled-tanh',
          note: 'Adds each 2 × 2 window, then multiplies by a trained coefficient and adds a trained bias.',
        },
        {
          kind: 'conv',
          name: 'C3',
          filters: 16,
          kernel: 5,
          inputsPerFilter: [3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 6],
          activation: 'scaled-tanh',
          note: 'Six maps read 3 of the S2 maps, nine read 4 and one reads all 6, so maps learn different features.',
        },
        { kind: 'pool', name: 'S4', op: 'subsample', size: 2, activation: 'scaled-tanh' },
        { kind: 'conv', name: 'C5', filters: 120, kernel: 5, activation: 'scaled-tanh' },
        { kind: 'dense', name: 'F6', units: 84, activation: 'scaled-tanh' },
        {
          kind: 'dense',
          name: 'Output',
          units: 10,
          bias: false,
          activation: 'rbf',
          note: 'Euclidean radial basis function units: each class scores the distance between F6 and a stored 84-value pattern.',
        },
      ],
    },
  },
  {
    id: 'alexnet',
    name: 'AlexNet',
    organization: 'University of Toronto',
    released: 2012,
    source: {
      title: 'ImageNet Classification with Deep Convolutional Neural Networks',
      url: 'https://proceedings.neurips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html',
    },
    trainingData: 'ImageNet, 1.2 million images in 1,000 classes',
    input: '224 × 224 color image',
    output: '1,000 classes',
    reported: '60 million parameters',
    note: 'The layers are split across two GPUs, as in the paper. Dropout on the first two fully connected layers is not shown.',
    network: {
      layers: [
        { kind: 'input', name: 'Image', shape: [3, 224, 224], description: '224 × 224 RGB pixels' },
        {
          kind: 'conv',
          name: 'conv1',
          filters: 96,
          kernel: 11,
          stride: 4,
          padding: 2,
          activation: 'relu',
          note: 'The paper gives a 224 × 224 input and 55 × 55 maps. Two pixels of padding make those sizes agree.',
        },
        { kind: 'norm', name: 'norm1', op: 'local-response' },
        { kind: 'pool', name: 'pool1', op: 'max', size: 3, stride: 2 },
        {
          kind: 'conv',
          name: 'conv2',
          filters: 256,
          kernel: 5,
          padding: 2,
          groups: 2,
          activation: 'relu',
          note: 'Each GPU’s 128 filters read only the 48 maps on the same GPU.',
        },
        { kind: 'norm', name: 'norm2', op: 'local-response' },
        { kind: 'pool', name: 'pool2', op: 'max', size: 3, stride: 2 },
        {
          kind: 'conv',
          name: 'conv3',
          filters: 384,
          kernel: 3,
          padding: 1,
          activation: 'relu',
          note: 'Reads the maps on both GPUs.',
        },
        {
          kind: 'conv',
          name: 'conv4',
          filters: 384,
          kernel: 3,
          padding: 1,
          groups: 2,
          activation: 'relu',
        },
        {
          kind: 'conv',
          name: 'conv5',
          filters: 256,
          kernel: 3,
          padding: 1,
          groups: 2,
          activation: 'relu',
        },
        { kind: 'pool', name: 'pool5', op: 'max', size: 3, stride: 2 },
        { kind: 'dense', name: 'fc6', units: 4096, activation: 'relu' },
        { kind: 'dense', name: 'fc7', units: 4096, activation: 'relu' },
        { kind: 'dense', name: 'fc8', units: 1000, activation: 'softmax' },
      ],
    },
  },
  {
    id: 'seq2seq',
    name: 'Sequence to Sequence',
    organization: 'Google',
    released: 2014,
    source: {
      title: 'Sequence to Sequence Learning with Neural Networks',
      url: 'https://arxiv.org/abs/1409.3215',
    },
    trainingData:
      'WMT’14 English to French, 12 million sentence pairs with 348 million French and 304 million English words',
    input: 'An English sentence',
    output: 'Its French translation, one word at a time',
    reported: '384 million parameters',
    note: 'The encoder reads the source sentence in reverse order.',
    network: {
      layers: [
        {
          kind: 'embedding',
          name: 'Source embedding',
          vocab: 160_000,
          width: 1000,
          group: 'Encoder',
        },
        {
          kind: 'recurrent',
          name: 'Encoder LSTM',
          cell: 'lstm',
          units: 1000,
          layers: 4,
          group: 'Encoder',
        },
        {
          kind: 'embedding',
          name: 'Target embedding',
          vocab: 80_000,
          width: 1000,
          group: 'Decoder',
        },
        {
          kind: 'recurrent',
          name: 'Decoder LSTM',
          cell: 'lstm',
          units: 1000,
          layers: 4,
          state: 'Encoder LSTM',
          group: 'Decoder',
          note: 'Starts from the encoder’s final state, which holds the whole source sentence.',
        },
        {
          kind: 'dense',
          name: 'Softmax',
          units: 80_000,
          activation: 'softmax',
          group: 'Decoder',
        },
      ],
    },
  },
  {
    id: 'vgg-16',
    name: 'VGG-16',
    organization: 'University of Oxford',
    released: 2014,
    source: {
      title: 'Very Deep Convolutional Networks for Large-Scale Image Recognition',
      url: 'https://arxiv.org/abs/1409.1556',
    },
    trainingData: 'ImageNet (ILSVRC-2012), 1.3 million images in 1,000 classes',
    input: '224 × 224 color image',
    output: '1,000 classes',
    reported: '138 million parameters',
    note: 'Configuration D in the paper. Dropout on the first two fully connected layers is not shown.',
    network: {
      layers: [
        { kind: 'input', name: 'Image', shape: [3, 224, 224], description: '224 × 224 RGB pixels' },
        ...vggBlock(1, 64, 2),
        ...vggBlock(2, 128, 2),
        ...vggBlock(3, 256, 3),
        ...vggBlock(4, 512, 3),
        ...vggBlock(5, 512, 3),
        { kind: 'dense', name: 'fc6', units: 4096, activation: 'relu', group: 'Classifier' },
        { kind: 'dense', name: 'fc7', units: 4096, activation: 'relu', group: 'Classifier' },
        { kind: 'dense', name: 'fc8', units: 1000, activation: 'softmax', group: 'Classifier' },
      ],
    },
  },
  {
    id: 'resnet-50',
    name: 'ResNet-50',
    organization: 'Microsoft Research',
    released: 2015,
    source: {
      title: 'Deep Residual Learning for Image Recognition',
      url: 'https://arxiv.org/abs/1512.03385',
    },
    trainingData: 'ImageNet 2012, 1.28 million images in 1,000 classes',
    input: '224 × 224 color image',
    output: '1,000 classes',
    reported: null,
    note: 'Counts include the scale and shift of each batch norm; their running statistics are not trained.',
    network: {
      layers: [
        { kind: 'input', name: 'Image', shape: [3, 224, 224], description: '224 × 224 RGB pixels' },
        {
          kind: 'conv',
          name: 'conv1',
          filters: 64,
          kernel: 7,
          stride: 2,
          padding: 3,
          bias: 'none',
          activation: 'relu',
        },
        { kind: 'norm', name: 'bn1', op: 'batch' },
        { kind: 'pool', name: 'pool1', op: 'max', size: 3, stride: 2, padding: 1 },
        { kind: 'residual', name: 'conv2_x', blocks: 3, width: 64, expansion: 4, stride: 1 },
        { kind: 'residual', name: 'conv3_x', blocks: 4, width: 128, expansion: 4, stride: 2 },
        { kind: 'residual', name: 'conv4_x', blocks: 6, width: 256, expansion: 4, stride: 2 },
        { kind: 'residual', name: 'conv5_x', blocks: 3, width: 512, expansion: 4, stride: 2 },
        { kind: 'global-pool', name: 'pool5' },
        { kind: 'dense', name: 'fc', units: 1000, activation: 'softmax' },
      ],
    },
  },
  {
    id: 'transformer',
    name: 'Transformer (base)',
    organization: 'Google',
    released: 2017,
    source: { title: 'Attention Is All You Need', url: 'https://arxiv.org/abs/1706.03762' },
    trainingData: 'WMT 2014 English-German, about 4.5 million sentence pairs',
    input: 'An English sentence as byte-pair tokens',
    output: 'Its German translation, one token at a time',
    reported: '65 million parameters',
    note: 'The paper reports 65 million parameters. The layers as the paper describes them, with a shared vocabulary of 37,000 tokens, give the total shown here. The two embeddings and the output layer share one matrix.',
    network: {
      layers: [
        {
          kind: 'embedding',
          name: 'Source embedding',
          vocab: 37_000,
          width: 512,
          positions: { kind: 'sinusoidal' },
          group: 'Encoder',
        },
        {
          kind: 'transformer',
          name: 'Encoder',
          role: 'encoder',
          layers: 6,
          heads: 8,
          ffn: 2048,
          norm: 'post',
          group: 'Encoder',
        },
        {
          kind: 'embedding',
          name: 'Target embedding',
          vocab: 37_000,
          width: 512,
          shares: 'Source embedding',
          positions: { kind: 'sinusoidal' },
          group: 'Decoder',
        },
        {
          kind: 'transformer',
          name: 'Decoder',
          role: 'decoder',
          layers: 6,
          heads: 8,
          ffn: 2048,
          attends: 'Encoder',
          norm: 'post',
          group: 'Decoder',
        },
        {
          kind: 'dense',
          name: 'Output',
          units: 37_000,
          bias: false,
          shares: 'Source embedding',
          activation: 'softmax',
          group: 'Decoder',
        },
      ],
    },
  },
];

export const NETWORK_SOURCE_PREFIX = 'builtin:';

export function networkSource(id: string): string {
  return `${NETWORK_SOURCE_PREFIX}${id}`;
}

export function networkLandmarkFor(source: string): NetworkLandmark | undefined {
  if (!source.startsWith(NETWORK_SOURCE_PREFIX)) return undefined;
  const id = source.slice(NETWORK_SOURCE_PREFIX.length);
  return NETWORK_LANDMARKS.find((model) => model.id === id);
}
