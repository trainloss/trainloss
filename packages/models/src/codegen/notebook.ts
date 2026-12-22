import type { GeneratedModel } from './pytorch';

/**
 * A Jupyter notebook around generated model code: the model, a check of its parameter
 * count, the same input the app ran, and a training loop for the model's data.
 */

/** The data a model trains on, as far as the notebook can set it up. */
export type TrainingData =
  /** MNIST digits resized to `size`, with pixel values mapped to `low`..`high`. */
  | { kind: 'mnist'; size: number; padding: number; low: number; high: number }
  /** A folder of images in one subfolder per class, such as ImageNet. */
  | { kind: 'image-folder'; size: number }
  /** Pairs of sentences for translation. */
  | { kind: 'sentence-pairs' }
  /** Labeled examples the reader supplies. */
  | { kind: 'custom' };

/** How the model's last layer scores its output, which sets the loss. */
export type OutputKind = 'logits' | 'distances' | 'tanh' | 'threshold' | 'other';

export interface NotebookPlan {
  title: string;
  generated: GeneratedModel;
  /** Edits made to the published design, in words. */
  changes: string[];
  /** Ablations, in words. */
  ablations: string[];
  /** Weights file next to the notebook, if the app had trained weights. */
  weightsFile: string | null;
  /**
   * True when the weights file holds every tensor the app ran with, trained or not, so
   * the notebook's numbers match the app's pass.
   */
  allWeights: boolean;
  /** Input saved next to the notebook as .npy, for networks that read a tensor. */
  inputFile: string | null;
  /** Token IDs for networks that read tokens, one list per forward argument. */
  tokens: { ids: number[]; labels: string[] }[] | null;
  /** Names of the output units, such as digits. */
  labels: string[] | null;
  output: OutputKind;
  training: TrainingData;
  /** One example's shape, such as [1, 32, 32]; null for networks that read words. */
  inputShape: readonly number[] | null;
  /** The vocabulary of each embedding, in the order `forward` takes its sequences. */
  vocabularies: readonly number[];
  /** Numbers in the last layer's output for one example (or one word). */
  outputs: number;
  /** Notes on the parameter count, such as PyTorch's second LSTM bias. */
  countNote: string | null;
  /** A paragraph for the end of the introduction, such as where the notebook sits. */
  note?: string;
}

export interface NotebookCell {
  kind: 'markdown' | 'code';
  source: string;
}

function cell(kind: 'markdown' | 'code', source: string): NotebookCell {
  return { kind, source };
}

export const notebookCell = cell;

/** A Jupyter notebook (nbformat 4.5) holding the cells in order. */
export function notebookDocument(cells: readonly NotebookCell[]): string {
  const written = cells.map(({ kind, source }, index) => {
    const lines = source
      .split('\n')
      .map((line, at, all) => (at < all.length - 1 ? `${line}\n` : line));
    const id = `trainloss-${(index + 1).toString(16).padStart(4, '0')}`;
    return kind === 'code'
      ? { cell_type: 'code', execution_count: null, id, metadata: {}, outputs: [], source: lines }
      : { cell_type: 'markdown', id, metadata: {}, source: lines };
  });
  return `${JSON.stringify(
    {
      cells: written,
      metadata: {
        kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' },
        language_info: { name: 'python' },
      },
      nbformat: 4,
      nbformat_minor: 5,
    },
    null,
    1,
  )}\n`;
}

function pythonList(values: readonly (string | number)[]): string {
  return `[${values.map((value) => (typeof value === 'string' ? JSON.stringify(value) : String(value))).join(', ')}]`;
}

function predictionCode(plan: NotebookPlan): string {
  const labels = plan.labels ? `labels = ${pythonList(plan.labels)}\n` : '';
  const name = (index: string) => (plan.labels ? `labels[${index}]` : index);
  switch (plan.output) {
    case 'logits':
      return `${labels}probabilities = out.softmax(-1).reshape(-1, out.shape[-1])[-1]
for p, i in zip(*probabilities.topk(min(5, probabilities.numel()))):
    print(f"{${name('int(i)')}}: {p.item():.1%}")`;
    case 'distances':
      return `${labels}distances = out[0]
for d, i in zip(*distances.topk(min(5, distances.numel()), largest=False)):
    print(f"{${name('int(i)')}}: distance {d.item():.2f}")`;
    case 'tanh':
      return `${labels}scores = out[0]
for s, i in zip(*scores.topk(min(5, scores.numel()))):
    print(f"{${name('int(i)')}}: {s.item():+.3f}")`;
    case 'threshold':
      return `${labels}print("Units that fired:", [${name('int(i)')} for i in out[0].nonzero().flatten()])`;
    case 'other':
      return 'print(out.shape)\nprint(out)';
  }
}

function lossCode(output: OutputKind): string {
  switch (output) {
    case 'logits':
      return 'loss = F.cross_entropy(out, labels)';
    case 'distances':
      return '# The class whose pattern is nearest should win: treat minus the distance as a score.\nloss = F.cross_entropy(-out, labels)';
    case 'tanh':
      return '# The 1989 network was trained toward +1 for the right class and -1 for the rest.\ntargets = F.one_hot(labels, out.shape[-1]).float() * 2 - 1\nloss = F.mse_loss(out, targets)';
    case 'threshold':
    case 'other':
      return 'loss = F.cross_entropy(out, labels)';
  }
}

function trainingCells(plan: NotebookPlan) {
  const { training, output } = plan;
  const inputs = plan.generated.inputs;
  if (output === 'threshold') {
    return [
      cell(
        'markdown',
        '## Training\n\nThreshold units have no gradient, so the perceptron learns with Rosenblatt’s rule instead of backpropagation: when a response unit is wrong, add the active association units to its weights (or subtract them). Supply `examples` as (image, label) pairs.',
      ),
      cell(
        'code',
        `def perceptron_rule(model, examples, epochs=20):
    """Rosenblatt's error-correcting rule on the last layer, the only one that learns."""
    layers = list(model.children())
    hidden, response = layers[0], layers[-1]
    for _ in range(epochs):
        mistakes = 0
        for image, label in examples:
            with torch.no_grad():
                active = (hidden(image.flatten()[None]) > 0).float()[0]
                fired = (response(active[None]) > 0).float()[0]
                target = torch.zeros_like(fired)
                target[label] = 1
                error = target - fired
                if error.abs().sum() > 0:
                    mistakes += 1
                    response.weight += error[:, None] * active[None]
        if mistakes == 0:
            break`,
      ),
    ];
  }
  if (training.kind === 'mnist') {
    const scale = training.high - training.low;
    return [
      cell(
        'markdown',
        `## Training on MNIST\n\nNeeds \`torchvision\` (\`pip install torchvision\`). Digits are ${training.size} × ${training.size} with pixel values from ${training.low} (background) to ${training.high} (ink), as TrainLoss feeds them.`,
      ),
      cell(
        'code',
        `from torchvision import datasets, transforms

prepare = transforms.Compose([
    transforms.Resize(${training.size - 2 * training.padding}),
    transforms.Pad(${training.padding}),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x * ${scale} + ${training.low}),
])
train = datasets.MNIST("data", train=True, download=True, transform=prepare)
test = datasets.MNIST("data", train=False, download=True, transform=prepare)
train_loader = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test, batch_size=1000)`,
      ),
      cell('code', trainLoop(output, 'images, labels', 'model(images)', 'Adam', 'lr=1e-3', 5)),
      cell('code', accuracyLoop(output)),
    ];
  }
  if (training.kind === 'image-folder') {
    return [
      cell(
        'markdown',
        `## Training on an image folder\n\nSet \`root\` to a folder with one subfolder per class, such as ImageNet’s training set. Images are cropped to ${training.size} × ${training.size} and normalized with the ImageNet mean and standard deviation, as TrainLoss feeds them.`,
      ),
      cell(
        'code',
        `from torchvision import datasets, transforms

root = "path/to/imagenet/train"
prepare = transforms.Compose([
    transforms.RandomResizedCrop(${training.size}),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
train_loader = torch.utils.data.DataLoader(
    datasets.ImageFolder(root, prepare), batch_size=64, shuffle=True, num_workers=4
)`,
      ),
      cell(
        'code',
        trainLoop(
          output,
          'images, labels',
          'model(images)',
          'SGD',
          'lr=0.01, momentum=0.9, weight_decay=5e-4',
          1,
        ),
      ),
    ];
  }
  if (training.kind === 'sentence-pairs') {
    const forward = inputs.length > 1 ? 'model(source, target[:, :-1])' : 'model(source)';
    return [
      cell(
        'markdown',
        '## Training on sentence pairs\n\nReplace `pairs` with your corpus. Words become IDs the same way TrainLoss makes them here, by hashing; a real run would use the tokenizer the paper used.',
      ),
      cell(
        'code',
        `import zlib

pairs = [
    ("the cat sleeps .", "le chat dort ."),
    ("i see the house .", "je vois la maison ."),
]


def ids(sentence, vocab, start=True):
    words = sentence.lower().split()
    body = [4 + zlib.crc32(word.encode()) % (vocab - 4) for word in words]
    return ([1] if start else []) + body + [2]


source_vocab = model.${firstEmbedding(plan)}.num_embeddings
target_vocab = source_vocab`,
      ),
      cell(
        'code',
        `optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
model.train()
for epoch in range(10):
    for english, other in pairs:
        source = torch.tensor([ids(english, source_vocab, start=False)])
        target = torch.tensor([ids(other, target_vocab)])
        out = ${forward}
        loss = F.cross_entropy(out.reshape(-1, out.shape[-1]), target[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch + 1}: loss {loss.item():.3f}")`,
      ),
    ];
  }
  const [vocabulary] = plan.vocabularies;
  const random = vocabulary
    ? `torch.randint(${vocabulary}, (64, 12))`
    : `torch.randn(${[64, ...(plan.inputShape ?? [])].join(', ')})`;
  return [
    cell(
      'markdown',
      '## Training\n\nThe examples below are random numbers, so the loop runs and shows the shapes it needs but has nothing to learn. Replace `inputs` and `labels` with your own: each label is the index of the right output.',
    ),
    cell(
      'code',
      `inputs = ${random}
labels = torch.randint(${plan.outputs}, (64,))
examples = torch.utils.data.TensorDataset(inputs, labels)
train_loader = torch.utils.data.DataLoader(examples, batch_size=16, shuffle=True)`,
    ),
    cell(
      'code',
      trainLoop(output, 'inputs, labels', `model(inputs)`, 'Adam', 'lr=1e-3', 5, {
        // A network that scores every word is read at the last one.
        lastWord: vocabulary !== undefined,
      }),
    ),
  ];
}

function firstEmbedding(plan: NotebookPlan): string {
  const match = /self\.(\w+) = nn\.Embedding/.exec(plan.generated.code);
  return match?.[1] ?? 'embedding';
}

function trainLoop(
  output: OutputKind,
  unpack: string,
  call: string,
  optimizer: string,
  args: string,
  epochs: number,
  { lastWord = false } = {},
): string {
  return `optimizer = torch.optim.${optimizer}(model.parameters(), ${args})
for epoch in range(${epochs}):
    model.train()
    for ${unpack} in train_loader:
        out = ${call}
${lastWord ? '        if out.dim() == 3:\n            out = out[:, -1]  # the answer after the last word\n' : ''}${lossCode(
    output,
  )
    .split('\n')
    .map((line) => `        ${line}`)
    .join('\n')}
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch + 1}: loss {loss.item():.4f}")`;
}

function accuracyLoop(output: OutputKind): string {
  const pick = output === 'distances' ? 'out.argmin(-1)' : 'out.argmax(-1)';
  return `model.eval()
correct = 0
with torch.no_grad():
    for images, labels in test_loader:
        out = model(images)
        correct += (${pick} == labels).sum().item()
print(f"test accuracy: {correct / len(test_loader.dataset):.2%}")`;
}

/** The notebook as nbformat 4 JSON. */
export function notebookJson(plan: NotebookPlan): string {
  const { generated } = plan;
  const intro = [
    `# ${plan.title}`,
    '',
    plan.allWeights
      ? 'Written by TrainLoss from the model view. The model below has the same layers, names and weights as the one the app draws and runs, so its numbers match the app’s pass.'
      : plan.weightsFile
        ? 'Written by TrainLoss from the model view. The model below has the same layers and names as the one the app draws and runs. The weights file holds the trained tensors; the rest start from PyTorch’s own initialization, so those numbers differ from the app’s pass until the model is trained.'
        : 'Written by TrainLoss from the model view. The model below has the same layers and names as the one the app draws and runs. It starts from PyTorch’s own initialization, so its numbers differ from the app’s pass until it is trained.',
  ];
  if (plan.changes.length) {
    intro.push(
      '',
      '**Changed from the published design:**',
      '',
      ...plan.changes.map((change) => `- ${change}`),
    );
  }
  if (plan.ablations.length) {
    intro.push('', '**Ablations:**', '', ...plan.ablations.map((change) => `- ${change}`));
  }
  if (plan.note) intro.push('', plan.note);
  const cells = [cell('markdown', intro.join('\n')), cell('code', generated.code.trimEnd())];
  const check = [
    `model = ${generated.className}()`,
    'count = sum(p.numel() for p in model.parameters())',
    'print(f"{count:,} trainable parameters")',
    `assert count == ${generated.parameters}, "The layer sizes differ from what TrainLoss counted"`,
  ];
  cells.push(cell('code', check.join('\n')));
  if (plan.countNote) cells.push(cell('markdown', plan.countNote));
  if (plan.weightsFile) {
    cells.push(
      cell(
        'code',
        `from safetensors.torch import load_file

state = load_file(${JSON.stringify(plan.weightsFile)})
model.load_state_dict(state, strict=False)
print(f"loaded {len(state)} tensors")
missing = [name for name, _ in model.named_parameters() if name not in state]
if missing:
    print("left untrained because the layer changed:", missing)`,
      ),
    );
  }
  if (generated.ablationCode) {
    cells.push(
      cell(
        'markdown',
        'Switch off the attention heads chosen in the app by zeroing their columns of the output projection.',
      ),
    );
    cells.push(cell('code', generated.ablationCode));
  }
  if (plan.inputFile || plan.tokens) {
    const load = plan.inputFile
      ? `import numpy as np\n\nx = torch.from_numpy(np.load(${JSON.stringify(plan.inputFile)}))[None]\nmodel.eval()\nwith torch.no_grad():\n    out = model(x)`
      : `${plan
          .tokens!.map(
            (sequence, index) =>
              `${generated.inputs[index] ?? `tokens_${index + 1}`} = torch.tensor([${pythonList(sequence.ids)}])  # ${sequence.labels.join(' ')}`,
          )
          .join(
            '\n',
          )}\nmodel.eval()\nwith torch.no_grad():\n    out = model(${generated.inputs.join(', ')})`;
    cells.push(
      cell(
        'markdown',
        '## Running the sample input\n\nThe input the app ran in its pass, so the output can be compared with the app’s.',
      ),
    );
    cells.push(cell('code', `${load}\n${predictionCode(plan)}`));
  }
  cells.push(...trainingCells(plan));
  return notebookDocument(cells);
}
