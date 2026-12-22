import { notebookJson, type NotebookPlan, type OutputKind, type TrainingData } from '../notebook';
import {
  fromImport,
  importBlock,
  stringAssignment,
  torchImports,
  wrapPython,
} from '../python-format';
import type { GeneratedModel } from '../pytorch';
import { pythonValue } from '../transformers';
import { parseArgsCode, RUNS_MODULE, WEIGHTS_MODULE } from './common';
import { moduleDocstring } from './docstring';
import {
  assemble,
  bulleted,
  commandBlock,
  layoutTree,
  type GeneratedProject,
  type ProjectCommand,
  type ProjectFile,
  type ProjectLayout,
  type ReadmeContext,
} from './layout';

/** A network built from layers, as the model view draws and runs it. */
export interface NetworkProjectPlan {
  title: string;
  folder: string;
  package: string;
  layout: ProjectLayout;
  /** False leaves out the README. */
  readme?: boolean;
  generated: GeneratedModel;
  /** One example's shape, such as [1, 32, 32]; null for networks that read words. */
  inputShape: number[] | null;
  /** The vocabulary of each embedding, in the order `forward` takes its sequences. */
  vocabularies: number[];
  /** Numbers in the last layer's output for one example (or one word). */
  outputs: number;
  output: OutputKind;
  training: TrainingData;
  labels: readonly string[] | null;
  /** The encoder reads the source sentence backwards, as the 2014 paper did. */
  reverseSource: boolean;
  /** Edits made to the published design, in words. */
  changes: string[];
  /** Ablations, in words. */
  ablations: string[];
  countNote: string | null;
  /** The weights the app ran with: every tensor, or only the trained ones. */
  weights: { bytes: Uint8Array; all: boolean } | null;
  /** The pass's input: a tensor as .npy bytes, or the sentence for each embedding. */
  sample: { kind: 'tensor'; bytes: Uint8Array } | { kind: 'sentences'; texts: string[] } | null;
  /**
   * A notebook in notebooks/ with its own copy of the code; null or left out writes none.
   * `tokens` holds the pass's word IDs for networks that read words.
   */
  notebook?: { tokens: NotebookPlan['tokens'] } | null;
}

/**
 * What the network reads: a tensor, one sentence (scored as a whole, so trained on labeled
 * sentences), or a source sentence and its translation so far.
 */
type Mode = 'tensor' | 'sentence' | 'pairs';

function modeOf(plan: NetworkProjectPlan): Mode {
  if (!plan.vocabularies.length) return 'tensor';
  return plan.vocabularies.length === 1 ? 'sentence' : 'pairs';
}

interface Defaults {
  epochs: number;
  batchSize: number;
  learningRate: string;
  sgd: boolean;
  weightDecay: string;
  dataDir: string;
  workers: number;
  logEvery: number;
}

function defaultsFor(plan: NetworkProjectPlan, mode: Mode): Defaults {
  const base: Defaults = {
    epochs: 5,
    batchSize: 32,
    learningRate: '1e-3',
    sgd: false,
    weightDecay: '0.0',
    dataDir: 'data',
    workers: 0,
    logEvery: 10,
  };
  if (mode === 'pairs')
    return { ...base, epochs: 10, learningRate: '1e-4', dataDir: 'samples', logEvery: 1 };
  if (mode === 'sentence') return base;
  switch (plan.training.kind) {
    case 'mnist':
      return { ...base, batchSize: 64, logEvery: 50 };
    case 'image-folder':
      return {
        ...base,
        epochs: 90,
        batchSize: 64,
        learningRate: '0.01',
        sgd: true,
        weightDecay: '5e-4',
        dataDir: 'data/imagenet',
        workers: 4,
        logEvery: 50,
      };
    default:
      return { ...base, epochs: plan.output === 'threshold' ? 20 : 5 };
  }
}

const pyTuple = (values: readonly number[]) =>
  values.length === 1 ? `(${values[0]},)` : `(${values.join(', ')})`;

/** A float as Python writes it, without JavaScript's rounding noise. */
const pyFloat = (value: number) => {
  const text = String(Number(value.toFixed(6)));
  return text.includes('.') || text.includes('e') ? text : `${text}.0`;
};

/** The names a block of helper code defines. */
function definedNames(code: string): string[] {
  return [...code.matchAll(/^(?:def|class) (\w+)/gm)].map((match) => match[1]!);
}

// --- Modules -----------------------------------------------------------------------------

function layersModule(plan: NetworkProjectPlan): string | null {
  const helpers = plan.generated.helpers;
  if (!helpers.length) return null;
  const imports = torchImports(helpers.join('\n'));
  return `${moduleDocstring(`Layers ${plan.title} uses that PyTorch does not have, written as TrainLoss runs them.`)}

${importBlock(imports.standard, imports.third)}


${helpers.join('\n\n\n')}
`;
}

function modelModule(plan: NetworkProjectPlan): string {
  const { generated } = plan;
  const used = generated.helpers
    .flatMap(definedNames)
    .filter((name) => new RegExp(`\\b${name}\\b`).test(generated.classCode));
  const imports = torchImports(`${generated.classCode}\n${generated.ablationCode ?? ''}`);
  const header = importBlock([...imports.standard, 'from pathlib import Path'], imports.third, [
    ...(used.length ? [fromImport('.layers', used)] : []),
    fromImport('.weights', ['load_weights']),
  ]);
  const ablation = generated.ablationCode
    ? `    # Attention heads switched off in TrainLoss: their share of the output projection is zero.
${generated.ablationCode
  .split('\n')
  .map((line) => `    ${line}`)
  .join('\n')}
`
    : '';
  const name = generated.className;
  return `${moduleDocstring(`${plan.title} as a PyTorch module.

TrainLoss wrote it from its model view, with the same layers and state-dict keys as the network the app draws and runs, so weights saved by the app load into it.`)}

${header}


${generated.classCode}


def build_model(weights: str | Path | None = None) -> ${name}:
    """The network, starting from \`weights\` (a .safetensors file) when one is given."""
    model = ${name}()
    if weights:
        missing = load_weights(model, weights)
        if missing:
            print(f"{len(missing)} tensors are not in {weights}; they keep their fresh values.")
${ablation}    return model
`;
}

function labelsModule(plan: NetworkProjectPlan): string | null {
  if (!plan.labels || plan.labels.length !== plan.outputs) return null;
  return `"""The name of each class, in the order of the network's outputs."""

${wrapPython(`LABELS = ${pythonValue([...plan.labels])}`)}
`;
}

function configModule(plan: NetworkProjectPlan, mode: Mode, defaults: Defaults): string {
  const pkg = plan.package;
  const texts = plan.sample?.kind === 'sentences' ? plan.sample.texts : [];
  const lines = [
    `"""Settings for training and running ${plan.title}."""`,
    '',
    'from dataclasses import dataclass',
    '',
  ];
  if (mode === 'tensor')
    lines.push(
      '# One example, as the network reads it.',
      `INPUT_SHAPE = ${pyTuple(plan.inputShape ?? [])}`,
    );
  else
    lines.push(
      '# The vocabulary of each sentence the network reads, in order.',
      `VOCABULARIES = ${pyTuple(plan.vocabularies)}`,
    );
  lines.push(
    `# Numbers the network gives for each ${mode === 'pairs' ? 'word, one per word in the vocabulary' : 'example, one per class'}.`,
    `OUTPUTS = ${plan.outputs}`,
    '',
    '# The weights TrainLoss ran with, from the project folder; None to start fresh.',
    `WEIGHTS: str | None = ${plan.weights ? JSON.stringify(`weights/${pkg}.safetensors`) : 'None'}`,
  );
  if (mode === 'tensor')
    lines.push(
      '# The input the app ran in its pass.',
      `SAMPLE: str | None = ${plan.sample?.kind === 'tensor' ? JSON.stringify(`samples/${pkg}-input.npy`) : 'None'}`,
    );
  if (mode !== 'tensor') {
    lines.push(
      '',
      '# Word IDs: 0 pads, 1 starts a sentence, 2 ends one and 3 is kept for unknown words.',
      '# Words hash to the IDs from 4 up, as in TrainLoss.',
      'PAD, START, END = 0, 1, 2',
      plan.reverseSource
        ? '# The encoder reads the source sentence backwards, as the 2014 paper did.'
        : '# Whether the first sentence is read backwards.',
      `REVERSE_SOURCE = ${plan.reverseSource ? 'True' : 'False'}`,
      '',
      '# The sentences the app ran in its pass.',
    );
    if (mode === 'pairs')
      lines.push(
        stringAssignment('SAMPLE_SOURCE', texts[0] ?? 'the cat sat on the mat .'),
        stringAssignment('SAMPLE_TARGET', texts[1] ?? ''),
      );
    else lines.push(stringAssignment('SAMPLE_TEXT', texts[0] ?? 'the cat sat on the mat .'));
  }
  const perceptron = plan.output === 'threshold';
  lines.push(
    '',
    '',
    '@dataclass',
    'class TrainConfig:',
    '    """Training settings. Each field is also an option of train.py, such as --epochs 3."""',
    '',
    `    epochs: int = ${defaults.epochs}`,
    `    batch_size: int = ${defaults.batchSize}`,
  );
  if (!perceptron) {
    lines.push(`    learning_rate: float = ${defaults.learningRate}`);
    if (defaults.sgd)
      lines.push(
        '    momentum: float = 0.9',
        '    # The learning rate falls tenfold after each lr_step_epochs epochs.',
        '    lr_step_epochs: int = 30',
      );
    lines.push(`    weight_decay: float = ${defaults.weightDecay}`);
  }
  lines.push(
    `    data_dir: str = ${JSON.stringify(defaults.dataDir)}`,
    '    out_dir: str = "runs"',
    `    workers: int = ${defaults.workers}`,
    '    seed: int = 0',
  );
  if (!perceptron)
    lines.push('    device: str = "auto"', `    log_every: int = ${defaults.logEvery}`);
  lines.push('');
  return wrapPython(lines.join('\n'));
}

const WORDS = `def words(sentence: str) -> list[str]:
    """Words and punctuation marks, lowercased, split as TrainLoss splits them."""
    return re.findall(r"(?:[^\\W_]|')+|[^\\s\\w]|_", sentence.lower())


def word_ids(sentence: str, vocab: int) -> list[int]:
    """Each word's ID: the same word always gets the same ID."""
    return [4 + zlib.crc32(word.encode("utf-8")) % (vocab - 4) for word in words(sentence)]


def source_ids(sentence: str) -> list[int]:
    """The first sentence as the network reads it."""
    ids = word_ids(sentence, VOCABULARIES[0])
    return ids[::-1] if REVERSE_SOURCE else ids`;

function pairsData(plan: NetworkProjectPlan): string {
  return `${moduleDocstring(`Sentence pairs for training ${plan.title}: one pair a line, the source sentence, a tab, then its translation.

Words become IDs by hashing, as TrainLoss makes them, since the papers did not publish their vocabularies. A real run would use a tokenizer instead.`)}

import re
import zlib
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .config import END, PAD, REVERSE_SOURCE, START, VOCABULARIES, TrainConfig


${WORDS}


def target_ids(sentence: str) -> list[int]:
    """The translation between a start and an end, so the model learns where to stop."""
    return [START, *word_ids(sentence, VOCABULARIES[1]), END]


def read_pairs(path: Path) -> list[tuple[str, str]]:
    """The (source, target) pairs in a tab-separated file."""
    if not path.exists():
        raise FileNotFoundError(f"No sentence pairs at {path}; the top of data.py says how.")
    rows = [line.split("\\t") for line in path.read_text(encoding="utf-8").splitlines()]
    return [(row[0], row[1]) for row in rows if len(row) >= 2 and row[0].strip()]


class SentencePairs(Dataset):
    """Pairs of sentences as word IDs."""

    def __init__(self, path: Path) -> None:
        self.pairs = read_pairs(path)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        source, target = self.pairs[index]
        return torch.tensor(source_ids(source)), torch.tensor(target_ids(target))


def collate(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch of pairs, each side padded to its longest sentence."""
    sources, targets = zip(*pairs)
    return (
        pad_sequence(list(sources), batch_first=True, padding_value=PAD),
        pad_sequence(list(targets), batch_first=True, padding_value=PAD),
    )


def vocabulary(path: Path) -> dict[int, str]:
    """The target words of the pairs in \`path\` by ID, to show the model's answers as words."""
    known = {PAD: "<pad>", START: "<s>", END: "</s>"}
    if path.exists():
        for _, target in read_pairs(path):
            for word in words(target):
                known.setdefault(word_ids(word, VOCABULARIES[1])[0], word)
    return known


def loaders(config: TrainConfig) -> tuple[DataLoader, None]:
    """Batches of (source, target) pairs from data_dir/pairs.tsv. There is no test set."""
    pairs = SentencePairs(Path(config.data_dir) / "pairs.tsv")
    return DataLoader(pairs, batch_size=config.batch_size, shuffle=True, collate_fn=collate), None
`;
}

function sentenceData(plan: NetworkProjectPlan): string {
  return `${moduleDocstring(`Labeled sentences for training ${plan.title}, from data_dir/sentences.tsv: one a line, the sentence, a tab, then its class index.

Words become IDs by hashing, as TrainLoss makes them. A real run would use a tokenizer instead.`)}

import re
import zlib
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, random_split

from .config import PAD, REVERSE_SOURCE, VOCABULARIES, TrainConfig


${WORDS}


class LabeledSentences(Dataset):
    """Sentences as word IDs, each with its class."""

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"No sentences at {path}; the top of data.py says how.")
        rows = [line.split("\\t") for line in path.read_text(encoding="utf-8").splitlines()]
        self.rows = [(row[0], int(row[1])) for row in rows if len(row) >= 2 and row[0].strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sentence, label = self.rows[index]
        return torch.tensor(source_ids(sentence)), label


def collate(rows: list[tuple[torch.Tensor, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch padded at the front, so every sentence ends at the last position."""
    sentences, labels = zip(*rows)
    flipped = pad_sequence([ids.flip(0) for ids in sentences], batch_first=True, padding_value=PAD)
    return flipped.flip(1), torch.tensor(labels)


def loaders(config: TrainConfig) -> tuple[DataLoader, DataLoader]:
    """Nine tenths of the sentences to train on, and the rest to test on."""
    sentences = LabeledSentences(Path(config.data_dir) / "sentences.tsv")
    test_size = max(1, len(sentences) // 10)
    generator = torch.Generator().manual_seed(config.seed)
    train, test = random_split(sentences, [len(sentences) - test_size, test_size], generator)
    return (
        DataLoader(train, batch_size=config.batch_size, shuffle=True, collate_fn=collate),
        DataLoader(test, batch_size=config.batch_size, collate_fn=collate),
    )
`;
}

function mnistData(
  plan: NetworkProjectPlan,
  training: Extract<TrainingData, { kind: 'mnist' }>,
): string {
  const scale = Number((training.high - training.low).toFixed(6));
  const low = Number(training.low.toFixed(6));
  const rescaled = !(scale === 1 && low === 0);
  const expression = [
    'x',
    scale === 1 ? '' : ` * ${pyFloat(scale)}`,
    low === 0 ? '' : low < 0 ? ` - ${pyFloat(-low)}` : ` + ${pyFloat(low)}`,
  ].join('');
  const steps = [
    'transforms.Grayscale()',
    `transforms.Resize(${training.size - 2 * training.padding})`,
    ...(training.padding ? [`transforms.Pad(${training.padding})`] : []),
    'transforms.ToTensor()',
    ...(rescaled ? ['transforms.Lambda(rescale)'] : []),
  ];
  return `${moduleDocstring(`MNIST, prepared as TrainLoss feeds ${plan.title}: digits ${training.size} × ${training.size}, with pixels from ${pyFloat(training.low)} (background) to ${pyFloat(training.high)} (ink). torchvision downloads it into data_dir on first use.`)}

${rescaled ? 'import torch\n' : ''}from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import TrainConfig
${
  rescaled
    ? `

def rescale(x: torch.Tensor) -> torch.Tensor:
    """Pixels from 0 to 1, moved to the range the network reads."""
    return ${expression}
`
    : ''
}

def transform() -> transforms.Compose:
    """A digit as the network reads it."""
    return transforms.Compose(
        [
${steps.map((step) => `            ${step},`).join('\n')}
        ]
    )


def loaders(config: TrainConfig) -> tuple[DataLoader, DataLoader]:
    """The 60,000 training digits, shuffled, and the 10,000 test digits."""
    prepare = transform()
    train = datasets.MNIST(config.data_dir, train=True, download=True, transform=prepare)
    test = datasets.MNIST(config.data_dir, train=False, download=True, transform=prepare)
    return (
        DataLoader(train, batch_size=config.batch_size, shuffle=True, num_workers=config.workers),
        DataLoader(test, batch_size=1000, num_workers=config.workers),
    )
`;
}

function imageFolderData(plan: NetworkProjectPlan, size: number): string {
  const resize = Math.round((size * 256) / 224);
  return `${moduleDocstring(`Images in one folder per class, such as ImageNet, cropped to ${size} × ${size} and normalized with ImageNet's mean and spread, as TrainLoss feeds ${plan.title}.

data_dir holds train/ and, if there is a test set, val/, each with one subfolder per class.`)}

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import TrainConfig

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def train_transform() -> transforms.Compose:
    """A training image: a random crop, sometimes flipped."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(${size}),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def transform() -> transforms.Compose:
    """An image as the network reads it outside training."""
    return transforms.Compose(
        [
            transforms.Resize(${resize}),
            transforms.CenterCrop(${size}),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def loaders(config: TrainConfig) -> tuple[DataLoader, DataLoader | None]:
    """Batches from data_dir/train, and from data_dir/val when it exists."""
    root = Path(config.data_dir)
    if not (root / "train").is_dir():
        raise FileNotFoundError(f"Put the training images in {root / 'train'}, a folder per class.")
    train = datasets.ImageFolder(root / "train", train_transform())
    train_loader = DataLoader(
        train, batch_size=config.batch_size, shuffle=True, num_workers=config.workers
    )
    if not (root / "val").is_dir():
        return train_loader, None
    val = datasets.ImageFolder(root / "val", transform())
    return train_loader, DataLoader(val, batch_size=config.batch_size, num_workers=config.workers)
`;
}

function customData(plan: NetworkProjectPlan): string {
  return `${moduleDocstring(`Your own examples for ${plan.title}, from data_dir/examples.npz: an \`inputs\` array of examples shaped like INPUT_SHAPE, and a \`labels\` array with each example's class index. Make the file with np.savez(path, inputs=inputs, labels=labels).`)}

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

from .config import INPUT_SHAPE, TrainConfig


def load_examples(path: Path) -> TensorDataset:
    """The examples in \`path\`, checked against the shape the network reads."""
    if not path.exists():
        raise FileNotFoundError(f"No examples at {path}; the top of data.py says how.")
    arrays = np.load(path)
    inputs = torch.from_numpy(arrays["inputs"]).float()
    labels = torch.from_numpy(arrays["labels"]).long()
    shape = tuple(inputs.shape[1:])
    if shape != INPUT_SHAPE:
        raise ValueError(f"The inputs are shaped {shape}; the network reads {INPUT_SHAPE}.")
    return TensorDataset(inputs, labels)


def loaders(config: TrainConfig) -> tuple[DataLoader, DataLoader]:
    """Nine tenths of the examples to train on, and the rest to test on."""
    examples = load_examples(Path(config.data_dir) / "examples.npz")
    test_size = max(1, len(examples) // 10)
    generator = torch.Generator().manual_seed(config.seed)
    train, test = random_split(examples, [len(examples) - test_size, test_size], generator)
    return (
        DataLoader(train, batch_size=config.batch_size, shuffle=True, num_workers=config.workers),
        DataLoader(test, batch_size=config.batch_size, num_workers=config.workers),
    )
`;
}

function dataModule(plan: NetworkProjectPlan, mode: Mode): string {
  if (mode === 'pairs') return pairsData(plan);
  if (mode === 'sentence') return sentenceData(plan);
  const { training } = plan;
  if (training.kind === 'mnist') return mnistData(plan, training);
  if (training.kind === 'image-folder') return imageFolderData(plan, training.size);
  return customData(plan);
}

function trainHeader(plan: NetworkProjectPlan, about: string): string {
  return moduleDocstring(`Trains ${plan.title}${about}: \`python -m ${plan.package}.train\`, with any TrainConfig field as an option, such as \`--epochs 3\`.

Each run writes its settings, metrics and weights to a folder in runs/, and TrainLoss charts the metrics in its Runs view as they are written.`);
}

const SAVE = (pkg: string) => `    save_weights(model, run / "${pkg}.safetensors")
    print(f"Saved the weights to {run / '${pkg}.safetensors'}")


if __name__ == "__main__":
    main()
`;

function optimizerCode(defaults: Defaults): string {
  if (defaults.sgd)
    return `    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    schedule = torch.optim.lr_scheduler.StepLR(optimizer, config.lr_step_epochs, gamma=0.1)`;
  return `    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )`;
}

function perceptronTrain(plan: NetworkProjectPlan): string {
  return `${moduleDocstring(`Trains ${plan.title} with Rosenblatt's rule: \`python -m ${plan.package}.train\`.

Threshold units have no gradient, so only the last layer learns: when a response unit is wrong, the active association units are added to its weights, or taken away. Each run writes its settings, metrics and weights to a folder in runs/.`)}

import argparse
from dataclasses import fields

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import WEIGHTS, TrainConfig
from .data import loaders
from .model import build_model
from .runs import start_run, write_metrics
from .weights import save_weights


${parseArgsCode(true)}


@torch.no_grad()
def perceptron_epoch(model: nn.Module, loader: DataLoader) -> int:
    """One pass of Rosenblatt's rule over the examples; returns how many it got wrong."""
    layers = list(model.children())
    hidden, response = layers[0], layers[-1]
    mistakes = 0
    for inputs, labels in loader:
        for example, label in zip(inputs, labels):
            active = (hidden(example.flatten()[None]) > 0).float()[0]
            fired = (response(active[None]) > 0).float()[0]
            target = torch.zeros_like(fired)
            target[label] = 1
            error = target - fired
            if error.abs().sum() > 0:
                mistakes += 1
                response.weight += error[:, None] * active[None]
    return mistakes


def main(argv: list[str] | None = None) -> None:
    config, weights = parse_args(argv)
    torch.manual_seed(config.seed)
    model = build_model(weights)
    train_loader, _ = loaders(config)
    run = start_run(config)
    print(f"Training; the run is in {run}")
    with open(run / "metrics.jsonl", "a", encoding="utf-8") as log:
        for epoch in range(1, config.epochs + 1):
            mistakes = perceptron_epoch(model, train_loader)
            write_metrics(log, {"step": epoch, "mistakes": mistakes})
            print(f"epoch {epoch}: {mistakes} mistakes")
            if mistakes == 0:
                break
${SAVE(plan.package)}`;
}

function pairsTrain(plan: NetworkProjectPlan, defaults: Defaults): string {
  const later = plan.vocabularies.slice(1).map(() => 'target[:, :-1]');
  return `${trainHeader(plan, ' on sentence pairs')}

import argparse
from dataclasses import fields

import torch
import torch.nn.functional as F

from .config import PAD, WEIGHTS, TrainConfig
from .data import loaders
from .model import build_model
from .runs import pick_device, start_run, write_metrics
from .weights import save_weights


${parseArgsCode(true)}


def main(argv: list[str] | None = None) -> None:
    config, weights = parse_args(argv)
    torch.manual_seed(config.seed)
    device = pick_device(config.device)
    model = build_model(weights).to(device)
    train_loader, _ = loaders(config)
${optimizerCode(defaults)}
    run = start_run(config)
    print(f"Training on {device}; the run is in {run}")
    step = 0
    with open(run / "metrics.jsonl", "a", encoding="utf-8") as log:
        for epoch in range(1, config.epochs + 1):
            model.train()
            total, batches = 0.0, 0
            for source, target in train_loader:
                source, target = source.to(device), target.to(device)
                # Each word of the translation is predicted from the words before it.
                out = model(source, ${later.join(', ')})
                loss = F.cross_entropy(
                    out.reshape(-1, out.shape[-1]), target[:, 1:].reshape(-1), ignore_index=PAD
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
                total, batches = total + loss.item(), batches + 1
                if step % config.log_every == 0:
                    write_metrics(log, {"step": step, "epoch": epoch, "loss": loss.item()})
            print(f"epoch {epoch}: mean loss {total / max(batches, 1):.4f}")
${SAVE(plan.package)}`;
}

function lossLines(output: OutputKind): string[] {
  switch (output) {
    case 'distances':
      return [
        '# The class whose stored pattern is nearest should win: minus the distance is its score.',
        'return F.cross_entropy(-out, labels)',
      ];
    case 'tanh':
      return [
        '# Trained toward +1 for the right class and -1 for the rest, as in 1989.',
        'targets = F.one_hot(labels, out.shape[-1]).float() * 2 - 1',
        'return F.mse_loss(out, targets)',
      ];
    default:
      return ['return F.cross_entropy(out, labels)'];
  }
}

function classifierTrain(plan: NetworkProjectPlan, mode: Mode, defaults: Defaults): string {
  const sentence = mode === 'sentence';
  const read = sentence ? 'scores(model(inputs.to(device)))' : 'model(inputs.to(device))';
  const pick = plan.output === 'distances' ? 'argmin' : 'argmax';
  return `${trainHeader(plan, sentence ? ' on labeled sentences' : '')}

import argparse
from dataclasses import fields

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .config import WEIGHTS, TrainConfig
from .data import loaders
from .model import build_model
from .runs import pick_device, start_run, write_metrics
from .weights import save_weights


${parseArgsCode(true)}
${
  sentence
    ? `

def scores(out: torch.Tensor) -> torch.Tensor:
    """A row of scores a sentence; a network that scores every word is read at the last."""
    return out[:, -1] if out.dim() == 3 else out
`
    : ''
}

def compute_loss(out: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """How far the network's answers are from the labels."""
${lossLines(plan.output)
  .map((line) => `    ${line}`)
  .join('\n')}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """The share of examples the network gets right."""
    model.eval()
    correct = total = 0
    for inputs, labels in loader:
        out = ${read}
        correct += (out.${pick}(-1) == labels.to(device)).sum().item()
        total += labels.numel()
    model.train()
    return correct / max(total, 1)


def main(argv: list[str] | None = None) -> None:
    config, weights = parse_args(argv)
    torch.manual_seed(config.seed)
    device = pick_device(config.device)
    model = build_model(weights).to(device)
    train_loader, test_loader = loaders(config)
${optimizerCode(defaults)}
    run = start_run(config)
    print(f"Training on {device}; the run is in {run}")
    step = 0
    with open(run / "metrics.jsonl", "a", encoding="utf-8") as log:
        for epoch in range(1, config.epochs + 1):
            model.train()
            total, batches = 0.0, 0
            for inputs, labels in train_loader:
                loss = compute_loss(${read}, labels.to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
                total, batches = total + loss.item(), batches + 1
                if step % config.log_every == 0:
                    write_metrics(log, {"step": step, "epoch": epoch, "loss": loss.item()})
${defaults.sgd ? '            schedule.step()\n' : ''}            summary = f"epoch {epoch}: mean loss {total / max(batches, 1):.4f}"
            if test_loader is not None:
                accuracy = evaluate(model, test_loader, device)
                write_metrics(log, {"step": step, "epoch": epoch, "eval/accuracy": accuracy})
                summary += f", test accuracy {accuracy:.2%}"
            print(summary)
${SAVE(plan.package)}`;
}

function trainModule(plan: NetworkProjectPlan, mode: Mode, defaults: Defaults): string {
  if (plan.output === 'threshold' && mode === 'tensor') return perceptronTrain(plan);
  if (mode === 'pairs') return pairsTrain(plan, defaults);
  return classifierTrain(plan, mode, defaults);
}

/** Lines that print what the network answered, given `out` and `name()`. */
function reportBody(output: OutputKind): string[] {
  switch (output) {
    case 'logits':
      return [
        '"""The five most likely classes, with their probabilities."""',
        'probabilities = out.reshape(-1, out.shape[-1])[-1].softmax(-1)',
        'top = probabilities.topk(min(5, probabilities.numel()))',
        'for p, index in zip(top.values.tolist(), top.indices.tolist()):',
        '    print(f"{name(index)}: {p:.1%}")',
      ];
    case 'distances':
      return [
        '"""The five classes whose stored patterns are nearest, with their distances."""',
        'distances = out.reshape(-1, out.shape[-1])[-1]',
        'nearest = distances.topk(min(5, distances.numel()), largest=False)',
        'for d, index in zip(nearest.values.tolist(), nearest.indices.tolist()):',
        '    print(f"{name(index)}: distance {d:.2f}")',
      ];
    case 'tanh':
      return [
        '"""The five classes with the highest scores; the network aims for +1 on the right one."""',
        'scores = out.reshape(-1, out.shape[-1])[-1]',
        'top = scores.topk(min(5, scores.numel()))',
        'for s, index in zip(top.values.tolist(), top.indices.tolist()):',
        '    print(f"{name(index)}: {s:+.3f}")',
      ];
    case 'threshold':
      return [
        '"""The response units that fired."""',
        'fired = (out.reshape(-1, out.shape[-1])[-1] > 0).nonzero().flatten().tolist()',
        'print("Fired:", ", ".join(name(index) for index in fired) or "none")',
      ];
    case 'other':
      return ['"""The network\'s output."""', 'print(tuple(out.shape))', 'print(out)'];
  }
}

function nameFunction(labels: boolean): string {
  return labels
    ? `def name(index: int) -> str:
    """A class's label."""
    return LABELS[index]`
    : `def name(index: int) -> str:
    """A class's index; the classes have no labels."""
    return str(index)`;
}

function tensorPredict(plan: NetworkProjectPlan, labels: boolean): string {
  const images = plan.training.kind === 'mnist' || plan.training.kind === 'image-folder';
  const sample = plan.sample?.kind === 'tensor';
  const loadImage = images
    ? `    else:
        # Images need Pillow and torchvision, which only this branch imports.
        from PIL import Image

        from .data import transform

        with Image.open(path) as image:
            x = transform()(image.convert("${plan.training.kind === 'mnist' ? 'L' : 'RGB'}"))`
    : `    else:
        raise ValueError(f"Expected a .npy file, not {path.name}.")`;
  return `${moduleDocstring(`Runs ${plan.title} on one input: \`python -m ${plan.package}.predict${sample ? ' [input]' : ' input'}\`.

The input is a NumPy array shaped like INPUT_SHAPE${images ? ', or an image file, prepared as training prepares it' : ''}.${sample ? ' Without one, it runs the sample input.' : ''}`)}

import argparse
from pathlib import Path

import numpy as np
import torch

${importBlock([fromImport('.config', ['INPUT_SHAPE', 'SAMPLE', 'WEIGHTS']), ...(labels ? [fromImport('.labels', ['LABELS'])] : []), fromImport('.model', ['build_model']), fromImport('.runs', ['use_utf8_output'])])}


${nameFunction(labels)}


def load_input(path: Path) -> torch.Tensor:
    """One input, as a batch of one."""
    if path.suffix == ".npy":
        x = torch.from_numpy(np.load(path)).float()
${loadImage}
    shape = tuple(x.shape)
    if shape != INPUT_SHAPE:
        raise ValueError(f"{path.name} is shaped {shape}; the network reads {INPUT_SHAPE}.")
    return x[None]


def report(out: torch.Tensor) -> None:
${reportBody(plan.output)
  .map((line) => `    ${line}`)
  .join('\n')}


def main(argv: list[str] | None = None) -> None:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default=SAMPLE, help="a .npy file${images ? ' or an image' : ''}")
    parser.add_argument("--weights", default=WEIGHTS, help="the .safetensors file to run with")
    args = parser.parse_args(argv)
    if args.input is None:
        parser.error("give an input file")
    model = build_model(args.weights).eval()
    with torch.no_grad():
        out = model(load_input(Path(args.input)))
    report(out)


if __name__ == "__main__":
    main()
`;
}

function pairsPredict(plan: NetworkProjectPlan): string {
  const later = plan.vocabularies.slice(1).map(() => 'target');
  return `${moduleDocstring(`Runs ${plan.title} on a sentence and the start of its translation:

    python -m ${plan.package}.predict "the cat sleeps ." "le chat"

It prints the words the model finds most likely to come next in the translation. Without sentences, it runs the ones the app ran.`)}

import argparse
from pathlib import Path

import torch

from .config import SAMPLE_SOURCE, SAMPLE_TARGET, START, VOCABULARIES, WEIGHTS
from .data import source_ids, vocabulary, word_ids
from .model import build_model
from .runs import use_utf8_output


def main(argv: list[str] | None = None) -> None:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default=SAMPLE_SOURCE)
    parser.add_argument("target", nargs="?", default=SAMPLE_TARGET, help="the translation so far")
    parser.add_argument("--weights", default=WEIGHTS, help="the .safetensors file to run with")
    parser.add_argument("--pairs", default="samples/pairs.tsv", help="pairs to name the words from")
    args = parser.parse_args(argv)
    model = build_model(args.weights).eval()
    source = torch.tensor([source_ids(args.source)])
    target = torch.tensor([[START, *word_ids(args.target, VOCABULARIES[1])]])
    with torch.no_grad():
        out = model(source, ${later.join(', ')})
    known = vocabulary(Path(args.pairs))
    probabilities = out.reshape(-1, out.shape[-1])[-1].softmax(-1)
    top = probabilities.topk(min(5, probabilities.numel()))
    for p, index in zip(top.values.tolist(), top.indices.tolist()):
        print(f"{known.get(index, f'word {index}')}: {p:.1%}")


if __name__ == "__main__":
    main()
`;
}

function sentencePredict(plan: NetworkProjectPlan, labels: boolean): string {
  return `${moduleDocstring(`Runs ${plan.title} on a sentence: \`python -m ${plan.package}.predict "the cat sleeps ."\`.

Without one, it runs the sentence the app ran.`)}

import argparse

import torch

${importBlock([fromImport('.config', ['SAMPLE_TEXT', 'WEIGHTS']), fromImport('.data', ['source_ids']), ...(labels ? [fromImport('.labels', ['LABELS'])] : []), fromImport('.model', ['build_model']), fromImport('.runs', ['use_utf8_output'])])}


${nameFunction(labels)}


def report(out: torch.Tensor) -> None:
${reportBody(plan.output)
  .map((line) => `    ${line}`)
  .join('\n')}


def main(argv: list[str] | None = None) -> None:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default=SAMPLE_TEXT)
    parser.add_argument("--weights", default=WEIGHTS, help="the .safetensors file to run with")
    args = parser.parse_args(argv)
    model = build_model(args.weights).eval()
    with torch.no_grad():
        out = model(torch.tensor([source_ids(args.text)]))
    report(out)


if __name__ == "__main__":
    main()
`;
}

function predictModule(plan: NetworkProjectPlan, mode: Mode, labels: boolean): string {
  if (mode === 'pairs') return pairsPredict(plan);
  if (mode === 'sentence') return sentencePredict(plan, labels);
  return tensorPredict(plan, labels);
}

function testModule(plan: NetworkProjectPlan, mode: Mode): string {
  const { generated } = plan;
  const pkg = plan.package;
  const name = generated.className;
  const all = Boolean(plan.weights?.all);
  const forward =
    mode === 'tensor'
      ? 'out = model(torch.randn(2, *INPUT_SHAPE))'
      : `out = model(${plan.vocabularies.map((vocab, index) => `torch.randint(4, ${vocab}, (2, ${index === 0 ? 5 : 4}))`).join(', ')})`;
  const configNames = [
    ...(mode === 'tensor' ? ['INPUT_SHAPE'] : []),
    'OUTPUTS',
    ...(all ? ['WEIGHTS'] : []),
  ];
  return `${moduleDocstring(`Checks that ${plan.title} is built as TrainLoss describes it.`)}

${importBlock(
  [...(all ? ['from pathlib import Path'] : [])],
  ['import torch'],
  [
    fromImport(`${pkg}.config`, configNames),
    fromImport(`${pkg}.model`, [name, 'build_model']),
    ...(all ? [fromImport(`${pkg}.weights`, ['load_weights'])] : []),
  ],
)}
${all ? '\n# The weights path is relative to the project folder.\nROOT = Path(__file__).resolve().parents[1]\n' : ''}

def test_parameter_count_matches_trainloss() -> None:
    model = ${name}()
    assert sum(p.numel() for p in model.parameters()) == ${generated.parameters.toLocaleString('en-US').replace(/,/g, '_')}


def test_forward_gives_one_number_per_output() -> None:
    model = build_model().eval()
    with torch.no_grad():
${wrapPython(`        ${forward}`)}
    assert out.shape[0] == 2
    assert out.shape[-1] == OUTPUTS
${
  all
    ? `

def test_the_weights_file_holds_every_tensor() -> None:
    assert WEIGHTS is not None
    assert load_weights(${name}(), ROOT / WEIGHTS) == []
`
    : ''
}`;
}

// --- README ------------------------------------------------------------------------------

function readme(plan: NetworkProjectPlan, mode: Mode, context: ReadmeContext): string {
  const dir = context.packageDir;
  const lines = [
    `# ${plan.title}`,
    '',
    `${plan.title} as a Python package, written by TrainLoss from its model view. The network has the same layers and state-dict keys as the one the app draws and runs, so weights move between them.`,
    '',
  ];
  if (!context.standalone)
    lines.push(
      'TrainLoss added this package to the project without changing the project’s own files. Its dependencies are listed under Use below.',
      '',
    );
  if (plan.changes.length)
    lines.push('Changed from the published design:', '', bulleted(plan.changes), '');
  if (plan.ablations.length)
    lines.push('Switched off in TrainLoss, and here too:', '', bulleted(plan.ablations), '');
  lines.push('## Files', '', '```text', layoutTree(context.files), '```', '');
  const data =
    mode === 'pairs'
      ? 'sentence pairs from `pairs.tsv`, a source and its translation a line, with words hashed to IDs as TrainLoss does.'
      : mode === 'sentence'
        ? 'labeled sentences from `data/sentences.tsv`, a sentence and its class index a line.'
        : plan.training.kind === 'mnist'
          ? 'MNIST, which torchvision downloads into `data/` on first use.'
          : plan.training.kind === 'image-folder'
            ? 'images in `data/imagenet/train` (and `val`), one subfolder per class, as ImageNet is laid out.'
            : 'your examples, from `data/examples.npz` (an `inputs` array and a `labels` array).';
  const modules = [
    `\`${dir}/model.py\`: the network as a PyTorch module, and \`build_model()\`, which loads weights.`,
    ...(plan.generated.helpers.length
      ? [`\`${dir}/layers.py\`: layers the network needs that PyTorch does not have.`]
      : []),
    `\`${dir}/config.py\`: the input and output sizes, file locations and training settings.`,
    ...(context.files.some((file) => file.path === `${dir}/labels.py`)
      ? [`\`${dir}/labels.py\`: the name of each class.`]
      : []),
    `\`${dir}/data.py\`: ${data}`,
    plan.output === 'threshold' && mode === 'tensor'
      ? `\`${dir}/train.py\`: Rosenblatt’s perceptron rule.`
      : `\`${dir}/train.py\`: the training loop.`,
    `\`${dir}/predict.py\`: runs the network and prints its answer.`,
    `\`${dir}/runs.py\`: the device, a folder for each run and its metrics log.`,
    `\`${dir}/weights.py\`: saving and loading weights as safetensors.`,
  ];
  lines.push('## Modules', '', bulleted(modules), '');
  if (context.notebook) {
    const steps = [
      'the model code',
      'a check of its parameter count',
      ...(plan.weights ? ['the weights'] : []),
      ...(plan.sample?.kind === 'tensor' || plan.notebook?.tokens ? ['the sample input'] : []),
    ];
    lines.push(
      '## Notebook',
      '',
      `\`${context.notebook}\` goes through the network a step at a time: ${steps.join(', ')} and a training loop. It holds its own copy of the code, so it runs without installing the package. Open it in TrainLoss or Jupyter.`,
      '',
    );
  }
  lines.push(
    '## Weights',
    '',
    plan.weights
      ? plan.weights.all
        ? `\`weights/${plan.package}.safetensors\` holds every weight the app ran with, so the network gives the numbers the app showed.`
        : `\`weights/${plan.package}.safetensors\` holds the weights that were trained; the rest start from PyTorch’s initialization.`
      : 'There is no weights file, so the network starts from PyTorch’s initialization. Train it, then pass the file a run saves to `predict` with `--weights`.',
    '',
  );
  if (plan.countNote) lines.push(plan.countNote, '');
  lines.push(
    '## Training runs',
    '',
    'Each run of `train` makes a folder in `runs/` with `config.json` (its settings), `metrics.jsonl` (a line of JSON every few steps) and the trained weights. Open this folder in TrainLoss and its Runs view charts the metrics while training goes on.',
    '',
    '## Use',
    '',
    'Run these from the project folder:',
    '',
    commandBlock(context.commands),
    '',
  );
  return lines.join('\n');
}

// --- The project -------------------------------------------------------------------------

export function networkProject(plan: NetworkProjectPlan): GeneratedProject {
  const mode = modeOf(plan);
  const pkg = plan.package;
  const defaults = defaultsFor(plan, mode);
  const images =
    mode === 'tensor' && (plan.training.kind === 'mnist' || plan.training.kind === 'image-folder');
  const dependencies = [
    'torch>=2.2',
    ...(images ? ['torchvision>=0.17', 'pillow>=10'] : []),
    ...(mode === 'tensor' ? ['numpy>=1.24'] : []),
    'safetensors>=0.4',
  ];
  const layers = layersModule(plan);
  const labels = labelsModule(plan);
  const className = plan.generated.className;
  const modules: ProjectFile[] = [
    {
      path: '__init__.py',
      text: `"""${plan.title}, written by TrainLoss."""

from .model import ${className}, build_model

__all__ = ["${className}", "build_model"]
__version__ = "0.1.0"
`,
    },
    { path: 'config.py', text: configModule(plan, mode, defaults) },
    ...(labels ? [{ path: 'labels.py', text: labels }] : []),
    ...(layers ? [{ path: 'layers.py', text: layers }] : []),
    { path: 'model.py', text: modelModule(plan) },
    { path: 'weights.py', text: WEIGHTS_MODULE },
    { path: 'data.py', text: dataModule(plan, mode) },
    { path: 'runs.py', text: RUNS_MODULE },
    { path: 'train.py', text: trainModule(plan, mode, defaults) },
    { path: 'predict.py', text: predictModule(plan, mode, Boolean(labels)) },
  ];
  const assets: ProjectFile[] = [];
  if (plan.weights) assets.push({ path: `weights/${pkg}.safetensors`, bytes: plan.weights.bytes });
  if (plan.sample?.kind === 'tensor')
    assets.push({ path: `samples/${pkg}-input.npy`, bytes: plan.sample.bytes });
  if (mode === 'pairs' && plan.sample?.kind === 'sentences')
    assets.push({
      path: 'samples/pairs.tsv',
      text: `${plan.sample.texts.slice(0, 2).join('\t')}\n`,
    });
  const run: ProjectCommand[] = [
    {
      label: mode === 'pairs' ? 'Train on samples/pairs.tsv' : 'Train',
      command: `python -m ${pkg}.train`,
    },
    {
      label:
        mode === 'tensor' && !plan.sample ? 'Run it on an input' : 'Run it on the sample input',
      command: `python -m ${pkg}.predict${mode === 'tensor' && !plan.sample ? ' input.npy' : ''}`,
    },
  ];
  return assemble(plan.layout, {
    title: plan.title,
    folder: plan.folder,
    package: pkg,
    dependencies,
    scripts: [
      { name: 'train', module: 'train' },
      { name: 'predict', module: 'predict' },
    ],
    modules,
    primary: 'model.py',
    tests: [{ path: 'test_model.py', text: testModule(plan, mode) }],
    assets,
    notebook: plan.notebook ? { path: `notebooks/${pkg}.ipynb`, text: notebook(plan) } : null,
    run,
    readme: plan.readme === false ? null : (context) => readme(plan, mode, context),
  });
}

/** The notebook the Export section writes, reading the project's weights and sample input. */
function notebook(plan: NetworkProjectPlan): string {
  const pkg = plan.package;
  const weightsFile = plan.weights ? `../weights/${pkg}.safetensors` : null;
  const inputFile = plan.sample?.kind === 'tensor' ? `../samples/${pkg}-input.npy` : null;
  const reads = [
    ...(weightsFile ? ['the weights from `weights/`'] : []),
    ...(inputFile ? ['the sample input from `samples/`'] : []),
  ];
  return notebookJson({
    title: plan.title,
    generated: plan.generated,
    changes: plan.changes,
    ablations: plan.ablations,
    weightsFile,
    allWeights: Boolean(plan.weights?.all),
    inputFile,
    tokens: plan.notebook?.tokens ?? null,
    labels: plan.labels ? [...plan.labels] : null,
    output: plan.output,
    training: plan.training,
    inputShape: plan.inputShape,
    vocabularies: plan.vocabularies,
    outputs: plan.outputs,
    countNote: plan.countNote,
    note: [
      'This notebook sits in the project’s `notebooks/` folder and holds its own copy of the code, so it runs without installing the package.',
      ...(reads.length ? [`It reads ${reads.join(' and ')}.`] : []),
    ].join(' '),
  });
}
