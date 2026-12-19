import {
  analyzeNetwork,
  inputMaps,
  LOCAL_RESPONSE,
  type Activation,
  type NetworkAnalysis,
  type NetworkLayer,
  type NetworkSpec,
} from '../network';
import {
  moduleNames,
  networkParameters,
  pytorchParameterCount,
  usesMapConv,
} from '../sim/parameters';
import type { Ablations } from '../sim/run';
import { wrapPython } from './python-format';

/**
 * PyTorch code for a network, written from the same description the app draws and runs.
 * Module names and state-dict keys match the app's, so weights move between them, and
 * every edit and ablation made in the app appears in the code.
 */

export interface CodeOptions {
  /** Shown in comments and the notebook title, such as "LeNet-5". */
  title: string;
  ablations?: Ablations;
}

export interface GeneratedModel {
  className: string;
  /** Python source: imports, helpers and the model class. */
  code: string;
  /** The helpers the class uses (functions and modules PyTorch lacks), each a block. */
  helpers: string[];
  /** The model class alone. */
  classCode: string;
  /** Parameters PyTorch will count, which the generated check asserts. */
  parameters: number;
  /** Paper-style count from the layer analysis. */
  analyzedParameters: number;
  /** Arguments `forward` takes, in order. */
  inputs: string[];
  /** Code that applies head ablations to built weights, or null when there are none. */
  ablationCode: string | null;
}

/** "LeNet-5" becomes LeNet5, "Mark I Perceptron" becomes MarkIPerceptron. */
export function className(title: string): string {
  const words = title
    .normalize('NFKD')
    .replace(/[^\w\s-]/g, ' ')
    .split(/[\s_-]+/)
    .filter(Boolean);
  let result = words.map((word) => word[0]!.toUpperCase() + word.slice(1)).join('');
  if (!result) result = 'Model';
  if (/^\d/.test(result)) result = `Model${result}`;
  return result;
}

const HELPERS = {
  scaledTanh: `def scaled_tanh(x):
    """LeCun's squashing function: 1.7159 tanh(2x / 3)."""
    return 1.7159 * torch.tanh(2 * x / 3)`,

  silence: `def silence(x, units, axis=1, value=0.0):
    """Sets maps or units along \`axis\` to \`value\`, as the ablation in TrainLoss does."""
    x = x.clone()
    index = [slice(None)] * x.dim()
    index[axis] = list(units)
    x[tuple(index)] = value
    return x`,

  sinusoids: `def sinusoids(positions, width, device=None):
    """Sinusoidal position encodings from "Attention Is All You Need"."""
    position = torch.arange(positions, device=device, dtype=torch.float32)[:, None]
    rates = 10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width)
    table = torch.zeros(positions, width, device=device)
    table[:, 0::2] = torch.sin(position / rates)
    table[:, 1::2] = torch.cos(position / rates[: width // 2])
    return table`,

  causalMask: `def causal_mask(size, device=None):
    """True above the diagonal: each position may not look at later ones."""
    return torch.ones(size, size, dtype=torch.bool, device=device).triu(1)`,

  mapConv: `class MapConv2d(nn.Module):
    """A convolution whose filters each read their own list of input maps.

    LeNet-5's C3 and the 1989 LeNet's H2 connect each map to only some maps of the layer
    before. \`bias="unit"\` gives every output unit its own bias, as the 1989 LeNet does.
    """

    def __init__(self, maps, kernel_size, stride=1, padding=0, bias="map", out_size=None):
        super().__init__()
        self.maps = [list(read) for read in maps]
        self.filters = nn.ModuleList(
            nn.Conv2d(len(read), 1, kernel_size, stride, padding, bias=bias == "map")
            for read in self.maps
        )
        self.bias = nn.Parameter(torch.zeros(len(self.maps), *out_size)) if bias == "unit" else None

    def forward(self, x):
        y = torch.cat([conv(x[:, read]) for conv, read in zip(self.filters, self.maps)], dim=1)
        return y if self.bias is None else y + self.bias`,

  subsample: `class Subsample(nn.Module):
    """LeNet's subsampling: add each window, then scale and shift each map."""

    def __init__(self, channels, size, stride=None):
        super().__init__()
        self.size = size
        self.stride = stride or size
        self.coef = nn.Parameter(torch.full((channels,), 1 / size**2))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        summed = F.avg_pool2d(x, self.size, self.stride) * self.size**2
        return summed * self.coef[None, :, None, None] + self.bias[None, :, None, None]`,

  rbf: `class RBFOutput(nn.Module):
    """Squared distance from the input to a stored pattern for each class. Smaller wins."""

    def __init__(self, inputs, classes):
        super().__init__()
        self.centers = nn.Parameter(torch.randint(0, 2, (classes, inputs)).float() * 2 - 1)

    def forward(self, x):
        return ((x[:, None, :] - self.centers[None]) ** 2).sum(-1)`,

  fixedLinear: `class FixedLinear(nn.Module):
    """Connections wired once at random and never trained, like the Mark I's plugboard."""

    def __init__(self, inputs, units, density):
        super().__init__()
        wired = (torch.rand(units, inputs) < density).float()
        signs = torch.randint(0, 2, (units, inputs)).float() * 2 - 1
        self.register_buffer("weight", wired * signs)

    def forward(self, x):
        return F.linear(x, self.weight)`,

  sharedBias: `class SharedBias(nn.Module):
    """The bias of an output layer that reuses an embedding table as its weights."""

    def __init__(self, units):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(units))`,

  bottleneck: `class Bottleneck(nn.Module):
    """A ResNet bottleneck block: 1 × 1 reduce, 3 × 3, 1 × 1 expand, plus a shortcut.

    The stride sits on the first 1 × 1 convolution, as in the paper. torchvision's
    ResNet-50 (v1.5) moves it to the 3 × 3 convolution.
    """

    def __init__(self, inputs, width, expansion, stride):
        super().__init__()
        out = width * expansion
        self.conv1 = nn.Conv2d(inputs, width, 1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, out, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out)
        self.downsample = None
        if stride != 1 or inputs != out:
            self.downsample = nn.Sequential(
                nn.Conv2d(inputs, out, 1, stride=stride, bias=False), nn.BatchNorm2d(out)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        shortcut = x if self.downsample is None else self.downsample(x)
        return F.relu(out + shortcut)`,
} as const;

type Helper = keyof typeof HELPERS;

function activationCall(
  activation: Activation | undefined,
  expression: string,
  uses: Set<Helper>,
): string {
  switch (activation) {
    case undefined:
    case 'linear':
    case 'rbf':
    case 'softmax':
      return expression;
    case 'relu':
      return `F.relu(${expression})`;
    case 'sigmoid':
      return `torch.sigmoid(${expression})`;
    case 'tanh':
      return `torch.tanh(${expression})`;
    case 'gelu':
      return `F.gelu(${expression})`;
    case 'scaled-tanh':
      uses.add('scaledTanh');
      return `scaled_tanh(${expression})`;
    case 'threshold':
      return `(${expression} > 0).float()`;
  }
}

function list(values: readonly number[]): string {
  return `[${values.join(', ')}]`;
}

function pythonFloat(value: number): string {
  return Number.isInteger(value) ? `${value}.0` : String(value);
}

/** Module constructor for a layer, or null for layers without one. */
function constructor(
  layer: NetworkLayer,
  analysis: NetworkAnalysis,
  index: number,
  uses: Set<Helper>,
): string | null {
  const entry = analysis.layers[index]!;
  const input = entry.input;
  switch (layer.kind) {
    case 'input':
    case 'global-pool':
      return null;
    case 'conv': {
      const channels = input![0]!;
      const stride = layer.stride ?? 1;
      const padding = layer.padding ?? 0;
      const bias = layer.bias ?? 'map';
      if (usesMapConv(layer)) {
        uses.add('mapConv');
        const maps = inputMaps(layer, channels);
        const args = [`[${maps.map(list).join(', ')}]`, `kernel_size=${layer.kernel}`];
        if (stride !== 1) args.push(`stride=${stride}`);
        if (padding) args.push(`padding=${padding}`);
        if (bias !== 'map') args.push(`bias="${bias}"`);
        if (bias === 'unit') args.push(`out_size=(${entry.output[1]}, ${entry.output[2]})`);
        return `MapConv2d(${args.join(', ')})`;
      }
      const args = [String(channels), String(layer.filters), `kernel_size=${layer.kernel}`];
      if (stride !== 1) args.push(`stride=${stride}`);
      if (padding) args.push(`padding=${padding}`);
      if ((layer.groups ?? 1) !== 1) args.push(`groups=${layer.groups}`);
      if (bias === 'none') args.push('bias=False');
      return `nn.Conv2d(${args.join(', ')})`;
    }
    case 'pool': {
      const stride = layer.stride ?? layer.size;
      if (layer.op === 'subsample') {
        uses.add('subsample');
        return `Subsample(${input![0]}, ${layer.size}${stride !== layer.size ? `, stride=${stride}` : ''})`;
      }
      const args = [String(layer.size)];
      if (stride !== layer.size) args.push(`stride=${stride}`);
      if (layer.padding) args.push(`padding=${layer.padding}`);
      return `nn.${layer.op === 'max' ? 'MaxPool2d' : 'AvgPool2d'}(${args.join(', ')})`;
    }
    case 'norm': {
      if (layer.op === 'local-response') {
        // PyTorch divides alpha by the window size; the paper does not.
        const alpha = LOCAL_RESPONSE.alpha * LOCAL_RESPONSE.size;
        return `nn.LocalResponseNorm(${LOCAL_RESPONSE.size}, alpha=${alpha}, beta=${LOCAL_RESPONSE.beta}, k=${pythonFloat(LOCAL_RESPONSE.k)})`;
      }
      if (layer.op === 'batch') {
        return input!.length === 3
          ? `nn.BatchNorm2d(${input![0]})`
          : `nn.BatchNorm1d(${input![0]})`;
      }
      return `nn.LayerNorm(${input![input!.length - 1]})`;
    }
    case 'dense': {
      const inputs = input!.reduce((total, size) => total * size, 1);
      if (layer.shares) {
        if (!(layer.bias ?? true)) return null;
        uses.add('sharedBias');
        return `SharedBias(${layer.units})`;
      }
      if (layer.activation === 'rbf') {
        uses.add('rbf');
        return `RBFOutput(${inputs}, ${layer.units})`;
      }
      if (layer.fixed) {
        uses.add('fixedLinear');
        return `FixedLinear(${inputs}, ${layer.units}, density=${Math.min(1, 40 / layer.units).toFixed(4)})`;
      }
      return `nn.Linear(${inputs}, ${layer.units}${(layer.bias ?? true) ? '' : ', bias=False'})`;
    }
    case 'embedding':
      if (layer.shares) return null;
      return `nn.Embedding(${layer.vocab}, ${layer.width})`;
    case 'recurrent': {
      const kind = { lstm: 'LSTM', gru: 'GRU', simple: 'RNN' }[layer.cell];
      const layers = layer.layers === 1 ? '' : `, num_layers=${layer.layers}`;
      return `nn.${kind}(${input![0]}, ${layer.units}${layers}, batch_first=True)`;
    }
    case 'residual': {
      uses.add('bottleneck');
      const out = layer.width * layer.expansion;
      const blocks = Array.from({ length: layer.blocks }, (_, block) =>
        block === 0
          ? `Bottleneck(${input![0]}, ${layer.width}, ${layer.expansion}, stride=${layer.stride})`
          : `Bottleneck(${out}, ${layer.width}, ${layer.expansion}, stride=1)`,
      );
      return `nn.Sequential(\n            ${blocks.join(',\n            ')},\n        )`;
    }
    case 'transformer': {
      const width = input![0]!;
      const decoderLayer = Boolean(layer.attends);
      const kind = decoderLayer ? 'TransformerDecoder' : 'TransformerEncoder';
      const args = [
        `d_model=${width}`,
        `nhead=${layer.heads}`,
        `dim_feedforward=${layer.ffn}`,
        'dropout=0.0',
        'batch_first=True',
      ];
      if (layer.norm === 'pre') args.push('norm_first=True');
      const norm = layer.norm === 'pre' ? `, norm=nn.LayerNorm(${width})` : '';
      const nested = decoderLayer ? '' : ', enable_nested_tensor=False';
      // One call; wrapPython splits it across lines as Ruff would.
      return `nn.${kind}(nn.${kind}Layer(${args.join(', ')}), num_layers=${layer.layers}${norm}${nested})`;
    }
  }
}

/** Writes the model class and the helpers it uses. */
export function generateModel(
  spec: NetworkSpec,
  options: CodeOptions,
  analysis: NetworkAnalysis = analyzeNetwork(spec),
): GeneratedModel {
  const ablations = options.ablations ?? { skipped: [], silenced: {} };
  const skipped = new Set(ablations.skipped);
  const names = moduleNames(spec);
  const uses = new Set<Helper>();
  const init: string[] = [];
  const body: string[] = [];
  const headAblations: string[] = [];
  const embeddings = spec.layers.filter((layer) => layer.kind === 'embedding');
  const inputs =
    spec.layers[0]?.kind === 'input'
      ? ['x']
      : embeddings.length === 1
        ? ['tokens']
        : embeddings.map((_, index) =>
            index === 0 ? 'source' : index === 1 ? 'target' : `tokens_${index + 1}`,
          );
  const referenced = new Set(
    spec.layers.flatMap((layer) =>
      layer.kind === 'recurrent' && layer.state
        ? [layer.state]
        : layer.kind === 'transformer' && layer.attends
          ? [layer.attends]
          : [],
    ),
  );
  let rank: 'maps' | 'vector' | 'sequence' = 'vector';
  let embeddingIndex = 0;
  const silencedLine = (id: string, axis: string, value = '0.0') => {
    const units = ablations.silenced[id];
    if (!units?.length) return;
    uses.add('silence');
    body.push(
      `x = silence(x, ${list(units)}, axis=${axis}${value !== '0.0' ? `, value=${value}` : ''})  # ablation`,
    );
  };

  spec.layers.forEach((layer, index) => {
    const name = names[index]!;
    const entry = analysis.layers[index]!;
    const made = constructor(layer, analysis, index, uses);
    if (made) init.push(`self.${name} = ${made}`);
    const axis = rank === 'sequence' || entry.sequence ? '-1' : '1';

    switch (layer.kind) {
      case 'input':
        rank = layer.shape.length === 3 ? 'maps' : 'vector';
        return;
      case 'embedding': {
        const argument = inputs[embeddingIndex] ?? inputs[inputs.length - 1]!;
        embeddingIndex += 1;
        const table = layer.shares
          ? names[spec.layers.findIndex((other) => other.name === layer.shares)]!
          : name;
        body.push(`x = self.${table}(${argument})`);
        if (layer.positions?.kind === 'sinusoidal') {
          uses.add('sinusoids');
          body.push(
            `x = x * math.sqrt(${layer.width}) + sinusoids(x.shape[1], ${layer.width}, x.device)`,
          );
        } else if (layer.positions?.kind === 'learned') {
          init.push(
            `self.${name}_positions = nn.Embedding(${layer.positions.length}, ${layer.width})`,
          );
          body.push(`x = x + self.${name}_positions(torch.arange(x.shape[1], device=x.device))`);
        }
        rank = 'sequence';
        silencedLine(layer.name, '-1');
        return;
      }
      default:
        break;
    }

    if (skipped.has(layer.name)) {
      body.push(`# ${layer.name} is skipped (ablation): x passes through unchanged`);
      return;
    }

    switch (layer.kind) {
      case 'conv':
      case 'pool':
      case 'norm':
        body.push(`x = ${activationCall(layer.activation, `self.${name}(x)`, uses)}`);
        silencedLine(layer.name, axis);
        return;
      case 'global-pool':
        body.push('x = x.mean(dim=(2, 3))');
        rank = 'vector';
        silencedLine(layer.name, '1');
        return;
      case 'dense': {
        if (rank === 'maps') {
          body.push('x = torch.flatten(x, 1)');
          rank = 'vector';
        }
        let call: string;
        if (layer.shares) {
          const table = names[spec.layers.findIndex((other) => other.name === layer.shares)]!;
          call = `F.linear(x, self.${table}.weight${(layer.bias ?? true) ? `, self.${name}.bias` : ''})`;
        } else call = `self.${name}(x)`;
        if (layer.activation === 'softmax') {
          body.push(`x = ${call}  # logits; softmax gives the probabilities`);
          silencedLine(layer.name, axis, 'float("-inf")');
        } else if (layer.activation === 'rbf') {
          body.push(`x = ${call}  # distances; the smallest wins`);
          silencedLine(layer.name, axis, 'float("inf")');
        } else {
          body.push(`x = ${activationCall(layer.activation, call, uses)}`);
          silencedLine(layer.name, axis);
        }
        return;
      }
      case 'recurrent': {
        const start = layer.state
          ? `, state_${names[spec.layers.findIndex((other) => other.name === layer.state)]}`
          : '';
        const keep = referenced.has(layer.name) ? `state_${name}` : '_';
        body.push(`x, ${keep} = self.${name}(x${start})`);
        silencedLine(`${layer.name}#${layer.layers}`, '-1');
        return;
      }
      case 'residual': {
        const blocks = Array.from(
          { length: layer.blocks },
          (_, block) => `${layer.name}#${block + 1}`,
        );
        const touched = blocks.some((id) => skipped.has(id) || ablations.silenced[id]?.length);
        if (!touched) {
          body.push(`x = self.${name}(x)`);
          return;
        }
        blocks.forEach((id, block) => {
          if (skipped.has(id)) {
            body.push(`# ${layer.name} block ${block + 1} is skipped (ablation)`);
            return;
          }
          body.push(`x = self.${name}[${block}](x)`);
          silencedLine(id, '1');
        });
        return;
      }
      case 'transformer': {
        const parts = Array.from(
          { length: layer.layers },
          (_, part) => `${layer.name}#${part + 1}`,
        );
        const skips = parts
          .filter((id) => skipped.has(id))
          .map((id) => Number(id.split('#')[1]) - 1);
        const causal = layer.role === 'decoder';
        if (causal) uses.add('causalMask');
        const memory = layer.attends
          ? `memory_${names[spec.layers.findIndex((other) => other.name === layer.attends)]}`
          : null;
        parts.forEach((id, part) => {
          const heads = ablations.silenced[id];
          if (!heads?.length) return;
          const width = entry.input![0]!;
          const size = width / layer.heads;
          for (const head of heads) {
            headAblations.push(
              `model.${name}.layers[${part}].self_attn.out_proj.weight[:, ${head * size}:${(head + 1) * size}] = 0  # ${layer.name} layer ${part + 1}, head ${head + 1}`,
            );
          }
        });
        if (causal) body.push('mask = causal_mask(x.shape[1], x.device)');
        if (!skips.length) {
          if (memory)
            body.push(`x = self.${name}(x, ${memory}, tgt_mask=mask, tgt_is_causal=True)`);
          else if (causal) body.push(`x = self.${name}(x, mask=mask, is_causal=True)`);
          else body.push(`x = self.${name}(x)`);
        } else {
          body.push(`for index, block in enumerate(self.${name}.layers):`);
          body.push(`    if index in ${list(skips)}:  # skipped (ablation)`);
          body.push('        continue');
          if (memory) body.push(`    x = block(x, ${memory}, tgt_mask=mask, tgt_is_causal=True)`);
          else if (causal) body.push('    x = block(x, src_mask=mask, is_causal=True)');
          else body.push('    x = block(x)');
          body.push(`if self.${name}.norm is not None:`);
          body.push(`    x = self.${name}.norm(x)`);
        }
        if (referenced.has(layer.name)) body.push(`memory_${name} = x`);
        return;
      }
    }
  });

  const name = className(options.title);
  const helperOrder: Helper[] = [
    'scaledTanh',
    'silence',
    'sinusoids',
    'causalMask',
    'mapConv',
    'subsample',
    'rbf',
    'fixedLinear',
    'sharedBias',
    'bottleneck',
  ];
  const helpers = helperOrder.filter((helper) => uses.has(helper)).map((helper) => HELPERS[helper]);
  const imports = [
    'import math',
    '',
    'import torch',
    'import torch.nn.functional as F',
    'from torch import nn',
  ];
  const indent = (lines: string[], depth: number) =>
    lines.map((line) => (line ? `${' '.repeat(depth)}${line}` : line)).join('\n');
  const classCode = wrapPython(
    [
      `class ${name}(nn.Module):`,
      `    """${options.title}, as described in TrainLoss."""`,
      '',
      '    def __init__(self):',
      '        super().__init__()',
      indent(init.length ? init : ['pass'], 8),
      '',
      `    def forward(self, ${inputs.join(', ')}):`,
      indent([...body, 'return x'], 8),
    ].join('\n'),
  );
  const code = [imports.join('\n'), ...helpers, classCode].join('\n\n\n') + '\n';
  const parameters = pytorchParameterCount(networkParameters(spec, analysis));
  const ablationCode = headAblations.length
    ? wrapPython(
        ['with torch.no_grad():', ...headAblations.map((line) => `    ${line}`)].join('\n'),
      )
    : null;
  return {
    className: name,
    code,
    helpers,
    classCode,
    parameters,
    analyzedParameters: analysis.total,
    inputs,
    ablationCode,
  };
}
