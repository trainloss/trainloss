import { describe, expect, it } from 'vitest';
import {
  analyzeNetwork,
  findModels,
  generateModel,
  networkParameters,
  NetworkWeights,
  notebookCode,
  runNetwork,
  type FoundModel,
  type PassInput,
} from '../src';

function network(found: FoundModel[], name: string) {
  const model = found.find((entry) => entry.kind === 'network' && entry.className === name);
  if (model?.kind !== 'network' || !model.spec) throw new Error(`No ${name}`);
  return model;
}

const LENET = `
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

NUM_CLASSES = 10

class Net(nn.Module):
    """A small CNN for MNIST."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)  # 26 x 26
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.dropout = nn.Dropout(0.25)
        # self.conv3 = nn.Conv2d(64, 128, 3)
        self.fc1 = nn.Linear(12 * 12 * 64, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return F.log_softmax(self.fc2(x), dim=1)

train = datasets.MNIST("data", train=True, download=True, transform=transforms.ToTensor())
`;

const CIFAR = `
import torch.nn as nn

class CifarNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding='same'),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, 10)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.flatten(1))

x = torch.randn(8, 3, 32, 32)
`;

describe('findModels', () => {
  it('reads a notebook CNN with the code’s names, activations and input size', () => {
    const found = findModels(LENET);
    const model = network(found, 'Net');
    expect(model.error).toBeNull();
    const layers = model.spec!.layers;
    expect(layers.map((layer) => layer.name)).toEqual([
      'input',
      'conv1',
      'conv2',
      'max_pool_2',
      'fc1',
      'fc2',
    ]);
    expect(layers[0]).toMatchObject({ kind: 'input', shape: [1, 28, 28] });
    expect(layers[1]).toMatchObject({ kind: 'conv', filters: 32, kernel: 3, activation: 'relu' });
    expect(layers[3]).toMatchObject({ kind: 'pool', op: 'max', size: 2 });
    expect(layers[5]).toMatchObject({ kind: 'dense', units: 10, activation: 'softmax' });
    expect(analyzeNetwork(model.spec!).total).toBe(320 + 18_496 + 1_179_776 + 1_290);
  });

  it('expands Sequential blocks the way PyTorch names them', () => {
    const model = network(findModels(CIFAR), 'CifarNet');
    expect(model.error).toBeNull();
    expect(model.spec!.layers.map((layer) => layer.name)).toEqual([
      'input',
      'features.0',
      'features.1',
      'features.3',
      'features.4',
      'features.6',
      'classifier',
    ]);
    expect(model.spec!.layers[2]).toMatchObject({ kind: 'norm', op: 'batch', activation: 'relu' });
    expect(model.spec!.layers[4]).toMatchObject({ kind: 'conv', padding: 1, activation: 'relu' });
  });

  it('finds torchvision and Hub models', () => {
    const found = findModels(`
from torchvision import models
backbone = models.resnet50(weights="IMAGENET1K_V2")
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
lm = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
`);
    expect(found).toContainEqual({ kind: 'builtin', id: 'resnet-50', call: 'models.resnet50' });
    expect(found).toContainEqual({
      kind: 'hub',
      repo: 'openai-community/gpt2',
      call: 'AutoModelForCausalLM.from_pretrained',
    });
    expect(found.filter((entry) => entry.kind === 'hub')).toHaveLength(1);
  });

  it('reads the code cells of a notebook', () => {
    const json = JSON.stringify({
      cells: [
        { cell_type: 'markdown', source: ['# Title'] },
        { cell_type: 'code', source: ['!pip install torch\n', 'import torch.nn as nn\n'] },
        {
          cell_type: 'code',
          source:
            'class M(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.fc = nn.Linear(784, 10)\n    def forward(self, x):\n        return self.fc(x.view(-1, 784))\n',
        },
      ],
    });
    const code = notebookCode(json);
    expect(code).not.toContain('pip install');
    const model = network(findModels(code), 'M');
    expect(model.spec!.layers[0]).toMatchObject({ kind: 'input', shape: [784] });
    expect(analyzeNetwork(model.spec!).total).toBe(7_850);
  });
});

describe('notebook models in the pass and the code', () => {
  const sources: [string, string][] = [
    [LENET, 'Net'],
    [CIFAR, 'CifarNet'],
    [
      `
import torch.nn as nn
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(784, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 10))
    def forward(self, x):
        return self.net(x.view(x.size(0), -1))
`,
      'MLP',
    ],
    [
      `
import torch.nn as nn
class TextClassifier(nn.Module):
    def __init__(self, vocab_size=5000, embed_dim=64, hidden=128, classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, classes)
    def forward(self, x):
        out, _ = self.lstm(self.embedding(x))
        return self.fc(out[:, -1])
`,
      'TextClassifier',
    ],
  ];

  it.each(sources.map(([code, name]) => [name, code] as const))(
    'runs %s and writes its code',
    (name, code) => {
      const model = network(findModels(code), name);
      expect(model.error).toBeNull();
      const spec = model.spec!;
      const analysis = analyzeNetwork(spec);
      const weights = new NetworkWeights(networkParameters(spec, analysis));
      const first = spec.layers[0]!;
      const input: PassInput =
        first.kind === 'input'
          ? {
              kind: 'tensor',
              tensor: {
                shape: first.shape,
                data: Float32Array.from(
                  { length: first.shape.reduce((a, b) => a * b, 1) },
                  (_, i) => Math.sin(i),
                ),
              },
            }
          : { kind: 'tokens', sequences: [{ ids: [3, 4, 5], labels: ['a', 'b', 'c'] }] };
      const steps = runNetwork(spec, weights, input, {}, analysis);
      expect(steps.at(-1)!.output.data.every(Number.isFinite)).toBe(true);
      const generated = generateModel(spec, { title: name }, analysis);
      expect(generated.code).toContain(`class ${name}`);
    },
  );
});
