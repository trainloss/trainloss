import { describe, expect, it } from 'vitest';
import {
  analyzeNetwork,
  findModels,
  generateModel,
  networkParameters,
  NetworkWeights,
  notebookCode,
  pytorchParameterCount,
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

const MLP = `
class MLP(nn.Module):
    def __init__(self, sizes=(784, 256, 128, 10)):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])])

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x
`;

const VGG = `
class Vgg(nn.Module):
    def __init__(self, cfg=[64, "M", 128, "M", 256, 256, "M"], classes=100):
        super().__init__()
        self.features = self.make_layers(cfg)
        self.classifier = nn.Sequential(nn.Linear(256 * 4 * 4, 512), nn.ReLU(True), nn.Dropout(), nn.Linear(512, classes))

    @staticmethod
    def make_layers(cfg):
        layers, c = [], 3
        for v in cfg:
            if v == "M":
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                layers += [nn.Conv2d(c, v, kernel_size=3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                c = v
        return nn.Sequential(*layers)

    def forward(self, x):
        return self.classifier(torch.flatten(self.features(x), 1))
`;

const RESNET = `
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = F.avg_pool2d(out, 4)
        return self.linear(out.view(out.size(0), -1))

def ResNet18():
    return ResNet(BasicBlock, [2, 2, 2, 2])
`;

/** A language model in the style of nanoGPT: a settings class, blocks and a tied output. */
const GPT = `
import math
from dataclasses import dataclass

class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            self.register_buffer("mask", torch.tril(torch.ones(config.block_size, config.block_size)))

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        if self.flash:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
            y = F.softmax(att, dim=-1) @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = nn.Sequential(nn.Linear(config.n_embd, 4 * config.n_embd), nn.GELU(), nn.Linear(4 * config.n_embd, config.n_embd))

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    bias: bool = True

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight
        for name, p in self.named_parameters():
            torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def forward(self, idx, targets=None):
        b, t = idx.size()
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss
`;

/** One module for each head, side by side, and sizes from the top of the file. */
const HEADS = `
n_embd, n_head, n_layer, block_size, vocab_size = 64, 4, 4, 32, 65

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * C ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        return wei @ self.value(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head)
        self.ffwd = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.ReLU(), nn.Linear(4 * n_embd, n_embd))
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T))
        return self.lm_head(self.ln_f(self.blocks(x)))
`;

const TRANSLATOR = `
class Encoder(nn.Module):
    def __init__(self, words, width, units):
        super().__init__()
        self.embedding = nn.Embedding(words, width)
        self.rnn = nn.LSTM(width, units, 2)

    def forward(self, src):
        outputs, (hidden, cell) = self.rnn(self.embedding(src))
        return hidden, cell

class Decoder(nn.Module):
    def __init__(self, words, width, units):
        super().__init__()
        self.words = words
        self.embedding = nn.Embedding(words, width)
        self.rnn = nn.LSTM(width, units, 2)
        self.out = nn.Linear(units, words)

    def forward(self, word, hidden, cell):
        output, (hidden, cell) = self.rnn(self.embedding(word.unsqueeze(0)), (hidden, cell))
        return self.out(output.squeeze(0)), hidden, cell

class Translator(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src, trg):
        outputs = torch.zeros(trg.shape[0], trg.shape[1], self.decoder.words)
        hidden, cell = self.encoder(src)
        word = trg[0, :]
        for t in range(1, trg.shape[0]):
            outputs[t], hidden, cell = self.decoder(word, hidden, cell)
            word = trg[t]
        return outputs

model = Translator(Encoder(1000, 64, 128), Decoder(800, 64, 128))
`;

describe('models built the way people write them', () => {
  /** What PyTorch counts in each model, from sum(p.numel() for p in model.parameters()). */
  const counts: [string, string, number][] = [
    ['MLP', MLP, 235_146],
    ['Vgg', VGG, 3_111_268],
    ['GPT', GPT, 124_475_904],
  ];

  it.each(counts)('finds every parameter of %s', (name, code, count) => {
    const { spec, error } = network(findModels(code), name);
    expect(error).toBeNull();
    expect(pytorchParameterCount(networkParameters(spec!))).toBe(count);
  });

  it('names layers made in loops as PyTorch does', () => {
    const { spec } = network(findModels(VGG), 'Vgg');
    expect(spec!.layers.map((layer) => layer.name).slice(0, 5)).toEqual([
      'input',
      'features.0',
      'features.1',
      'features.3',
      'features.4',
    ]);
    expect(spec!.layers[0]).toMatchObject({ shape: [3, 32, 32] });
  });

  it('follows blocks and says which parts run beside them', () => {
    const found = findModels(RESNET);
    // The block takes sizes that only ResNet gives it, so it is not a model of its own.
    expect(found.map((model) => model.kind === 'network' && model.className)).toEqual(['ResNet']);
    const { spec, notes, error } = network(found, 'ResNet');
    expect(error).toBeNull();
    expect(spec!.layers).toHaveLength(37);
    expect(spec!.layers[3]).toMatchObject({ kind: 'conv', name: 'layer1.0.conv1', filters: 64 });
    expect(notes.slice(1)).toEqual([
      'layer2.0.shortcut, layer3.0.shortcut and layer4.0.shortcut run beside these layers and are not drawn.',
      '8 shortcuts that add an earlier output back are not drawn.',
      'The model in the code has 11,173,962 parameters. As drawn, it has 11,000,138.',
    ]);
  });

  it('puts the blocks of a language model together into one stack', () => {
    const { spec, notes } = network(findModels(GPT), 'GPT');
    expect(spec!.layers).toEqual([
      {
        kind: 'embedding',
        name: 'transformer.wte',
        vocab: 50_304,
        width: 768,
        positions: { kind: 'learned', length: 1024 },
      },
      {
        kind: 'transformer',
        name: 'transformer.h',
        role: 'decoder',
        layers: 12,
        heads: 12,
        ffn: 3072,
        norm: 'pre',
      },
      {
        kind: 'dense',
        name: 'lm_head',
        units: 50_304,
        bias: false,
        shares: 'transformer.wte',
      },
    ]);
    expect(notes).toEqual([
      'transformer.h is drawn as standard transformer layers. In the code, the feed-forward layer uses GELU instead of ReLU.',
    ]);
  });

  it('reads attention with a module for each head', () => {
    const { spec, notes } = network(findModels(HEADS), 'LanguageModel');
    expect(spec!.layers[1]).toMatchObject({ kind: 'transformer', layers: 4, heads: 4, ffn: 256 });
    expect(notes).toEqual([
      'blocks is drawn as standard transformer layers. In the code, the attention has no biases in its queries, keys and values.',
      'The model in the code has 209,729 parameters. As drawn, it has 210,497.',
    ]);
  });

  it('reads PyTorch’s own transformer layers', () => {
    const { spec } = network(
      findModels(`
class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(1000, 64)
        layer = nn.TransformerEncoderLayer(64, 4, 256, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.head = nn.Linear(64, 2)
    def forward(self, ids):
        return self.head(self.encoder(self.embed(ids)).mean(1))
`),
      'Classifier',
    );
    expect(spec!.layers[1]).toMatchObject({
      name: 'encoder',
      role: 'encoder',
      layers: 3,
      heads: 4,
    });
    expect(pytorchParameterCount(networkParameters(spec!))).toBe(214_082);
  });

  it('starts a decoder from the last state of its encoder', () => {
    const { spec, error } = network(findModels(TRANSLATOR), 'Translator');
    expect(error).toBeNull();
    expect(spec!.layers.map((layer) => layer.name)).toEqual([
      'encoder.embedding',
      'encoder.rnn',
      'decoder.embedding',
      'decoder.rnn',
      'decoder.out',
    ]);
    expect(spec!.layers[3]).toMatchObject({ kind: 'recurrent', state: 'encoder.rnn' });
  });

  it('keeps layers that weigh the maps of a block off the way through it', () => {
    const { spec, notes } = network(
      findModels(`
class Squeeze(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc1 = nn.Linear(c, c // 4)
        self.fc2 = nn.Linear(c // 4, c)
    def forward(self, x):
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean((2, 3))))))
        return x * w[:, :, None, None]

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.se = Squeeze(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64, 10)
    def forward(self, x):
        x = self.se(F.relu(self.conv1(x)))
        return self.fc(self.conv2(x).mean([2, 3]))
`),
      'Net',
    );
    expect(spec!.layers.map((layer) => layer.kind)).toEqual([
      'input',
      'conv',
      'conv',
      'global-pool',
      'dense',
    ]);
    expect(notes).toContain('se runs beside these layers and is not drawn.');
  });
});

describe('what a drawing leaves out', () => {
  const wrap = (init: string, forward: string, args = '') => `
class Net(nn.Module):
    def __init__(self${args}):
        super().__init__()
        ${init.trim().split('\n').join('\n        ')}
    def forward(self, x):
        ${forward.trim().split('\n').join('\n        ')}
`;

  it('says when most of a model cannot be drawn', () => {
    const { error, notes } = network(
      findModels(
        wrap(
          `self.up = nn.ConvTranspose2d(100, 64, 4)
self.out = nn.Conv2d(64, 3, 3)`,
          'return self.out(F.relu(self.up(x)))',
        ),
      ),
      'Net',
    );
    expect(error).toBe('TrainLoss can draw less than half of its 104,195 parameters.');
    expect(notes).toContain('TrainLoss cannot draw up (ConvTranspose2d) yet.');
  });

  it('names the layers forward() does not use', () => {
    const { notes } = network(
      findModels(
        wrap(
          `self.a = nn.Linear(8, 8)
self.b = nn.Linear(8, 4)`,
          'return self.a(x)',
        ),
      ),
      'Net',
    );
    expect(notes).toEqual([
      'The input is 8 values, which is what a reads.',
      'forward() does not use b.',
      'The model in the code has 108 parameters. As drawn, it has 72.',
    ]);
  });

  it('tells about parts of other packages and layers that read both ways', () => {
    const { notes } = network(
      findModels(
        `from torchvision import models\n${wrap(
          `self.backbone = models.resnet18(weights=None)
self.fc = nn.Linear(1000, 5)`,
          'return self.fc(self.backbone(x))',
        )}`,
      ),
      'Net',
    );
    expect(notes).toContain(
      'TrainLoss cannot draw backbone (torchvision.models.resnet18) yet, and does not count its parameters.',
    );
    const both = network(
      findModels(
        wrap(
          `self.embed = nn.Embedding(100, 16)
self.lstm = nn.LSTM(16, 8, bidirectional=True)
self.fc = nn.Linear(16, 2)`,
          'return self.fc(self.lstm(self.embed(x))[0])',
        ),
      ),
      'Net',
    );
    expect(both.error).toBeNull();
    expect(both.notes[0]).toBe('lstm reads both ways; it is drawn reading one way.');
  });

  it('says which arguments the file does not give', () => {
    const { spec, notes } = network(
      findModels(
        wrap(
          `self.conv = nn.Conv2d(1, 8, 3)
self.fc1 = nn.Linear(5408, 32)
self.fc2 = nn.Linear(32, classes)`,
          'return self.fc2(F.relu(self.fc1(F.relu(self.conv(x)).flatten(1))))',
          ', classes',
        ),
      ),
      'Net',
    );
    expect(spec!.layers).toHaveLength(3);
    expect(notes).toContain(
      'The sizes of fc2 could not be read, since the file does not say what classes is.',
    );
  });

  it('uses the arguments of the model the file makes', () => {
    const code = `${wrap('self.fc = nn.Linear(inputs, 10)', 'return self.fc(x)', ', inputs')}
def main():
    model = Net(inputs=12).to("cuda")

if __name__ == "__main__":
    main()
`;
    expect(network(findModels(code), 'Net').spec!.layers[0]).toMatchObject({ shape: [12] });
  });

  it('reads a class next to code it cannot follow', () => {
    const code = `%matplotlib inline
x = = 1
while True: pass
def broken(:
${wrap('self.fc = nn.Linear(4, 2)', 'return self.fc(x)')}
raise SystemExit
`;
    expect(network(findModels(code), 'Net').spec!.layers).toHaveLength(2);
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
