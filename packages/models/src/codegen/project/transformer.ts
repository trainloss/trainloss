import { ADAPT_SOURCE } from '../adapt-source';
import { fromImport, importBlock, stringAssignment, wrapPython } from '../python-format';
import { pythonValue, transformerNotebookJson, type TransformerCodePlan } from '../transformers';
import { parseArgsCode, RUNS_MODULE } from './common';
import { moduleDocstring } from './docstring';
import {
  assemble,
  bulleted,
  commandBlock,
  layoutTree,
  type GeneratedProject,
  type ProjectFile,
  type ProjectLayout,
  type ReadmeContext,
} from './layout';

/** A Hugging Face model, as the model view loads, edits and runs it. */
export interface TransformerProjectPlan {
  folder: string;
  package: string;
  layout: ProjectLayout;
  code: TransformerCodePlan;
  /** False leaves out the README. */
  readme?: boolean;
  /** True adds a notebook in notebooks/, with its own copy of the code. */
  notebook?: boolean;
}

/** What a project's notebook says about where it sits. */
const NOTEBOOK_NOTE =
  'This notebook sits in the project’s `notebooks/` folder and holds its own copy of the code, so it runs without installing the package.';

const edited = (code: TransformerCodePlan) => Object.keys(code.overrides).length > 0;

function sortedHeads(code: TransformerCodePlan): [string, number[]][] {
  return Object.entries(code.ablations.heads)
    .filter(([, list]) => list.length > 0)
    .map(([layer, list]): [string, number[]] => [layer, list.slice().sort((a, b) => a - b)])
    .sort(([a], [b]) => Number(a) - Number(b));
}

function configModule(plan: TransformerProjectPlan): string {
  const { code } = plan;
  const heads = sortedHeads(code)
    .map(([layer, list]) => `${layer}: ${pythonValue(list)}`)
    .join(', ');
  return wrapPython(`"""Settings for loading, training and running ${code.title}."""

from dataclasses import dataclass

# The checkpoint: a Hugging Face Hub repository or a local folder.
${stringAssignment('REFERENCE', code.reference)}
REVISION: str | None = ${code.revision ? JSON.stringify(code.revision) : 'None'}

# Settings changed in TrainLoss. An edited model starts from the checkpoint's weights.
CONFIG_OVERRIDES: dict[str, object] = ${pythonValue(code.overrides)}

# Layers skipped and attention heads switched off in TrainLoss, counted from 0.
SKIP_LAYERS: list[int] = ${pythonValue(code.ablations.skip.slice().sort((a, b) => a - b))}
SILENCED_HEADS: dict[int, list[int]] = {${heads}}

# The text the app ran in its pass.
${stringAssignment('PROMPT', code.text)}


@dataclass
class TrainConfig:
    """Training settings. Each field is also an option of train.py, such as --epochs 3."""

    data: str = "samples/train.txt"
    epochs: int = 1
    batch_size: int = 8
    block_size: int = 256
    learning_rate: float = ${edited(code) ? '1e-4' : '2e-5'}
    weight_decay: float = 0.01
    warmup_steps: int = 50
    grad_accumulation: int = 1
    max_grad_norm: float = 1.0
    eval_fraction: float = 0.05
    out_dir: str = "runs"
    seed: int = 0
    device: str = "auto"
    log_every: int = 10
`);
}

function modelModule(plan: TransformerProjectPlan): string {
  const { code } = plan;
  const changed = edited(code);
  const causal = code.causal;
  const classes = causal ? ['AutoModelForCausalLM'] : ['AutoModel', 'AutoModelForMaskedLM'];
  const about = [
    changed
      ? 'with the settings changed in the app, started from the checkpoint’s trained weights'
      : '',
    code.ablationLines.length ? 'with the same layers skipped and heads switched off' : '',
  ].filter(Boolean);
  const header = importBlock(
    [
      ...(changed ? ['import copy'] : []),
      ...(!causal && changed ? ['from typing import Any'] : []),
    ],
    [
      'import torch',
      fromImport('transformers', [
        ...classes,
        'AutoTokenizer',
        'PreTrainedModel',
        'PreTrainedTokenizerBase',
      ]),
    ],
    [
      fromImport('.ablations', changed ? ['apply_ablations', 'find_layers'] : ['apply_ablations']),
      ...(changed ? [fromImport('.adapt', ['adapt_weights'])] : []),
      fromImport('.config', [...(changed ? ['CONFIG_OVERRIDES'] : []), 'REFERENCE', 'REVISION']),
    ],
  );
  const modelClass = causal ? 'AutoModelForCausalLM' : 'model_class';
  const fromCheckpoint = changed
    ? `

def from_checkpoint(${causal ? '' : 'model_class: Any'}) -> PreTrainedModel:
    """The checkpoint with the settings changed in TrainLoss, started from its trained weights.

    Tensors that keep their shape are copied. Added layers, heads and units copy trained
    ones, with the weights that write into the residual stream set to zero, as in TrainLoss.
    """
    trained = ${modelClass}.from_pretrained(REFERENCE, revision=REVISION)
    config = copy.deepcopy(trained.config)
    for key, value in CONFIG_OVERRIDES.items():
        setattr(config, key, value)
    torch.manual_seed(0)
    model = ${modelClass}.from_config(config, dtype=trained.dtype)
    report = adapt_weights(
        model,
        find_layers(model, config.num_hidden_layers),
        trained,
        find_layers(trained, trained.config.num_hidden_layers),
        config,
        trained.config,
    )
    print(f"{report.copied} tensors copied, {report.reshaped} reshaped, {report.fresh} new")
    for note in report.notes:
        print(note)
    return model
`
    : '';
  const checkpoint = changed
    ? `from_checkpoint(${causal ? '' : 'model_class'})`
    : `${modelClass}.from_pretrained(REFERENCE, revision=REVISION)`;
  const signature = causal
    ? 'def load_model(device: torch.device | str = "cpu", path: str | None = None) -> PreTrainedModel:'
    : `def load_model(
    device: torch.device | str = "cpu", path: str | None = None, masked_lm: bool = False
) -> PreTrainedModel:`;
  return `${moduleDocstring(`Loads ${code.title} as TrainLoss ran it${about.length ? `: ${about.join(', and ')}` : ''}.`)}

${header}


def load_tokenizer(path: str | None = None) -> PreTrainedTokenizerBase:
    """The checkpoint's tokenizer, or the one train.py saved with a model in \`path\`."""
    source, revision = (path, None) if path else (REFERENCE, REVISION)
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
${fromCheckpoint}

${signature}
    """The model on \`device\`, in evaluation mode: the checkpoint as TrainLoss ran it, or the
    model train.py saved in \`path\`.${causal ? '' : ' With `masked_lm`, it keeps the head that fills in hidden\n    tokens, which training needs.'}
    """
${causal ? '' : '    model_class = AutoModelForMaskedLM if masked_lm else AutoModel\n'}    if path:
        model = ${modelClass}.from_pretrained(path)
    else:
        model = ${checkpoint}
    apply_ablations(model)
    return model.to(device).eval()
`;
}

const ABLATIONS_MODULE = `"""Skipping layers and switching off attention heads with hooks, as TrainLoss does.

Both lists are in config.py. With nothing in them, apply_ablations changes nothing.
"""

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from .config import SILENCED_HEADS, SKIP_LAYERS

# Where model families keep the projection that takes the heads' outputs.
ATTENTION_OUTPUTS = (
    "o_proj",
    "out_proj",
    "attn.c_proj",
    "attention.dense",
    "attention.output.dense",
)


def find_layers(model: nn.Module, count: int) -> nn.ModuleList:
    """The module list that holds the transformer blocks."""
    for module in model.modules():
        if isinstance(module, nn.ModuleList) and len(module) == count:
            return module
    raise ValueError("Could not find the model's layers")


def attention_output(layer: nn.Module) -> nn.Module:
    """The projection whose input holds each head's output side by side."""
    for name, module in layer.named_modules():
        if "mlp" in name:
            continue
        if any(name == path or name.endswith("." + path) for path in ATTENTION_OUTPUTS):
            return module
    raise ValueError("Could not find the attention output projection")


def skip_layer(layer: nn.Module) -> list[RemovableHandle]:
    """Hooks that make \`layer\` pass its input through unchanged."""
    held: dict[str, torch.Tensor] = {}

    def remember(module, args, kwargs):
        held["input"] = args[0] if args else kwargs["hidden_states"]

    def replace(module, args, kwargs, output):
        if isinstance(output, tuple | list):
            return type(output)([held["input"], *output[1:]])
        return held["input"]

    return [
        layer.register_forward_pre_hook(remember, with_kwargs=True),
        layer.register_forward_hook(replace, with_kwargs=True),
    ]


def silence_heads(layer: nn.Module, heads: list[int], head_count: int) -> list[RemovableHandle]:
    """A hook that zeroes the chosen heads' share of the attention output."""

    def zero(module, args):
        values = args[0].clone()
        size = values.shape[-1] // head_count
        for head in heads:
            values[..., head * size : (head + 1) * size] = 0
        return (values, *args[1:])

    return [attention_output(layer).register_forward_pre_hook(zero)]


def apply_ablations(model: nn.Module) -> list[RemovableHandle]:
    """Hooks for config.py's skipped layers and silenced heads; remove() undoes each."""
    if not SKIP_LAYERS and not SILENCED_HEADS:
        return []
    config = model.config
    layers = find_layers(model, config.num_hidden_layers)
    hooks: list[RemovableHandle] = []
    for index in SKIP_LAYERS:
        hooks += skip_layer(layers[index])
    for index, heads in SILENCED_HEADS.items():
        hooks += silence_heads(layers[index], heads, config.num_attention_heads)
    return hooks
`;

const DATA_MODULE = `"""Text for training: a plain text file, tokenized and cut into blocks of equal length.

Lines are joined with the end-of-text token between them, so no block is spent on
padding. A share of the blocks is held out to measure the loss on text the model has not
trained on.
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import PreTrainedTokenizerBase

from .config import TrainConfig


def blocks(ids: list[int], size: int) -> torch.Tensor:
    """\`ids\` cut into rows of \`size\`; a text shorter than a row makes one shorter row."""
    if len(ids) < size:
        return torch.tensor([ids]) if ids else torch.empty(0, size, dtype=torch.long)
    count = len(ids) // size
    return torch.tensor(ids[: count * size]).view(count, size)


def read_ids(path: Path, tokenizer: PreTrainedTokenizerBase) -> list[int]:
    """The tokens of each line of text in \`path\`, with an end-of-text token after each."""
    if not path.exists():
        raise FileNotFoundError(f"Put the text to train on in {path}.")
    separator = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    ids: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            ids += tokenizer(line, add_special_tokens=False)["input_ids"] + separator
    return ids


def loaders(
    config: TrainConfig, tokenizer: PreTrainedTokenizerBase
) -> tuple[DataLoader, DataLoader | None]:
    """Shuffled training blocks, and the held-out blocks when the text makes enough."""
    rows = blocks(read_ids(Path(config.data), tokenizer), config.block_size)
    if len(rows) == 0:
        raise ValueError(f"{config.data} holds no text.")
    held = int(len(rows) * config.eval_fraction)
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(config.seed))
    train_rows, held_rows = rows[order[held:]], rows[order[:held]]
    train = DataLoader(TensorDataset(train_rows), batch_size=config.batch_size, shuffle=True)
    if not held:
        return train, None
    return train, DataLoader(TensorDataset(held_rows), batch_size=config.batch_size)
`;

function trainModule(plan: TransformerProjectPlan): string {
  const { code } = plan;
  const causal = code.causal;
  const batcher = causal
    ? `def next_token_batches(device: torch.device) -> Batcher:
    """Batches whose labels are their inputs; the model shifts them to predict each next token."""

    def make(ids: torch.Tensor) -> dict[str, torch.Tensor]:
        ids = ids.to(device)
        return {"input_ids": ids, "labels": ids}

    return make`
    : `def masked_batches(tokenizer: PreTrainedTokenizerBase, device: torch.device) -> Batcher:
    """Batches with 15% of their tokens hidden; the model learns to fill them in."""
    collate = DataCollatorForLanguageModeling(tokenizer, mlm_probability=0.15)

    def make(ids: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = collate([{"input_ids": row} for row in ids])
        return {key: value.to(device) for key, value in batch.items()}

    return make`;
  const header = importBlock(
    [
      'import argparse',
      'import math',
      'from collections.abc import Callable',
      'from dataclasses import fields',
    ],
    [
      'import torch',
      'from torch.utils.data import DataLoader',
      fromImport('transformers', [
        ...(causal ? [] : ['DataCollatorForLanguageModeling', 'PreTrainedTokenizerBase']),
        'PreTrainedModel',
        'get_cosine_schedule_with_warmup',
      ]),
    ],
    [
      fromImport('.config', ['TrainConfig']),
      fromImport('.data', ['loaders']),
      fromImport('.model', ['load_model', 'load_tokenizer']),
      fromImport('.runs', ['pick_device', 'start_run', 'write_metrics']),
    ],
  );
  return `${moduleDocstring(`Trains ${code.title} on your own text: \`python -m ${plan.package}.train --data my.txt\`, with any TrainConfig field as an option.

${causal ? 'Each token is predicted from the tokens before it.' : 'A share of the tokens is hidden and the model learns to fill them in.'} Each run writes its settings, metrics and the trained model to a folder in runs/, and TrainLoss charts the metrics in its Runs view as they are written.`)}

${header}

# Turns a block of token IDs into the model's inputs and labels.
Batcher = Callable[[torch.Tensor], dict[str, torch.Tensor]]


${parseArgsCode(false)}


${batcher}


@torch.no_grad()
def evaluate(model: PreTrainedModel, loader: DataLoader, make_batch: Batcher) -> float:
    """The mean loss on the held-out blocks that have one."""
    model.eval()
    losses = [model(**make_batch(ids)).loss.item() for (ids,) in loader]
    model.train()
    found = [loss for loss in losses if not math.isnan(loss)]
    return sum(found) / len(found) if found else math.nan


def main(argv: list[str] | None = None) -> None:
    config = parse_args(argv)
    torch.manual_seed(config.seed)
    device = pick_device(config.device)
    tokenizer = load_tokenizer()
    model = load_model(device${causal ? '' : ', masked_lm=True'})
    model.train()
    make_batch = ${causal ? 'next_token_batches(device)' : 'masked_batches(tokenizer, device)'}
    train_loader, eval_loader = loaders(config, tokenizer)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    steps = math.ceil(len(train_loader) / config.grad_accumulation) * config.epochs
    warmup = min(config.warmup_steps, steps // 10)
    schedule = get_cosine_schedule_with_warmup(optimizer, warmup, steps)
    run = start_run(config)
    print(f"Training on {device} for {steps} steps; the run is in {run}")
    step = 0
    with open(run / "metrics.jsonl", "a", encoding="utf-8") as log:
        for epoch in range(1, config.epochs + 1):
            for index, (ids,) in enumerate(train_loader, start=1):
                loss = model(**make_batch(ids)).loss / config.grad_accumulation
                # A block with nothing to predict (one token, or none hidden) has no loss.
                if not loss.isnan():
                    loss.backward()
                if index % config.grad_accumulation and index != len(train_loader):
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                step += 1
                if step % config.log_every == 0 or step == steps:
                    value = loss.item() * config.grad_accumulation
                    lr = schedule.get_last_lr()[0]
                    write_metrics(log, {"step": step, "epoch": epoch, "loss": value, "lr": lr})
            if eval_loader is not None:
                eval_loss = evaluate(model, eval_loader, make_batch)
                write_metrics(log, {"step": step, "epoch": epoch, "eval/loss": eval_loss})
                print(f"epoch {epoch}: held-out loss {eval_loss:.3f}")
    model.save_pretrained(run / "model")
    tokenizer.save_pretrained(run / "model")
    print(f"Saved the model to {run / 'model'}; run it with --model {run / 'model'}")


if __name__ == "__main__":
    main()
`;
}

function runModule(plan: TransformerProjectPlan): ProjectFile {
  const { code } = plan;
  if (code.causal)
    return {
      path: 'generate.py',
      text: `${moduleDocstring(`Runs ${code.title} on a text: \`python -m ${plan.package}.generate "The capital of France is"\`.

Prints the tokens most likely to come next, then continues the text. Without a text, it runs the one the app ran.`)}

import argparse

import torch

from .config import PROMPT
from .model import load_model, load_tokenizer
from .runs import pick_device, use_utf8_output


def main(argv: list[str] | None = None) -> None:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default=PROMPT)
    parser.add_argument("--tokens", type=int, default=30, help="how many tokens to add")
    parser.add_argument("--sample", action="store_true", help="sample instead of picking the top")
    parser.add_argument("--model", help="a model folder saved by train.py")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = pick_device(args.device)
    tokenizer = load_tokenizer(args.model)
    model = load_model(device, args.model)
    inputs = tokenizer(args.text, return_tensors="pt").to(device)
    with torch.no_grad():
        probabilities = model(**inputs).logits[0, -1].float().softmax(-1)
    top = probabilities.topk(min(10, probabilities.numel()))
    for p, index in zip(top.values.tolist(), top.indices.tolist()):
        print(f"{tokenizer.decode([index])!r:>20} {p:.2%}")
    written = model.generate(
        **inputs,
        max_new_tokens=args.tokens,
        do_sample=args.sample,
        pad_token_id=tokenizer.pad_token_id,
    )
    print(tokenizer.decode(written[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
`,
    };
  return {
    path: 'embed.py',
    text: `${moduleDocstring(`Runs ${code.title} on a text: \`python -m ${plan.package}.embed "A sentence."\`.

Prints each token with the length of its vector from the last layer, then the mean of the vectors, which stands for the whole text. Without a text, it runs the one the app ran.`)}

import argparse

import torch

from .config import PROMPT
from .model import load_model, load_tokenizer
from .runs import pick_device, use_utf8_output


def main(argv: list[str] | None = None) -> None:
    use_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", default=PROMPT)
    parser.add_argument("--model", help="a model folder saved by train.py")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    device = pick_device(args.device)
    tokenizer = load_tokenizer(args.model)
    model = load_model(device, args.model)
    inputs = tokenizer(args.text, return_tensors="pt").to(device)
    with torch.no_grad():
        states = model(**inputs).last_hidden_state[0].float()
    tokens = [tokenizer.decode([index]) for index in inputs["input_ids"][0].tolist()]
    for token, vector in zip(tokens, states):
        print(f"{token!r:>16} {vector.norm():.3f}")
    print("text vector:", [round(value, 4) for value in states.mean(0).tolist()])


if __name__ == "__main__":
    main()
`,
  };
}

function testModule(plan: TransformerProjectPlan): string {
  const pkg = plan.package;
  return `"""Checks the parts of the project that run without downloading the model."""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

${fromImport(`${pkg}.ablations`, ['find_layers', 'silence_heads', 'skip_layer'])}
${fromImport(`${pkg}.config`, ['TrainConfig'])}
${fromImport(`${pkg}.data`, ['blocks'])}


def tiny_model() -> LlamaForCausalLM:
    """A small random model, so the tests need no download."""
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    return LlamaForCausalLM(config).eval()


def test_blocks_cut_text_into_equal_rows() -> None:
    assert blocks(list(range(10)), 4).tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_a_short_text_makes_one_row() -> None:
    assert blocks([1, 2, 3], 8).tolist() == [[1, 2, 3]]


def test_the_training_settings_are_usable() -> None:
    config = TrainConfig()
    assert config.epochs > 0
    assert 0 <= config.eval_fraction < 1


def test_the_layers_are_found() -> None:
    assert len(find_layers(tiny_model(), 2)) == 2


def test_a_skipped_layer_passes_its_input_through() -> None:
    model = tiny_model()
    layer = model.model.layers[0]
    seen: dict[str, torch.Tensor] = {}

    def keep_input(module, args, kwargs):
        seen["input"] = args[0] if args else kwargs["hidden_states"]

    def keep_output(module, args, kwargs, output):
        seen["output"] = output[0] if isinstance(output, tuple | list) else output

    layer.register_forward_pre_hook(keep_input, with_kwargs=True)
    skip_layer(layer)
    layer.register_forward_hook(keep_output, with_kwargs=True)
    with torch.no_grad():
        model(torch.tensor([[1, 2, 3]]))
    assert torch.equal(seen["input"], seen["output"])


def test_silenced_heads_change_the_output_until_removed() -> None:
    model = tiny_model()
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        before = model(ids).logits
        hooks = silence_heads(model.model.layers[0], [0, 1], 2)
        after = model(ids).logits
        for hook in hooks:
            hook.remove()
        again = model(ids).logits
    assert not torch.allclose(before, after)
    assert torch.allclose(before, again)
`;
}

function readme(plan: TransformerProjectPlan, context: ReadmeContext): string {
  const { code } = plan;
  const dir = context.packageDir;
  const changed = edited(code);
  const lines = [
    `# ${code.title}`,
    '',
    `${code.title} as a Python package, written by TrainLoss from its model view. It loads \`${code.reference}\`${code.revision ? ` at revision \`${code.revision}\`` : ''} with Hugging Face Transformers${changed ? ', builds it with the settings changed in the app and starts it from the checkpoint’s trained weights, as the app does' : ''}.`,
    '',
  ];
  if (!context.standalone)
    lines.push(
      'TrainLoss added this package to the project without changing the project’s own files. Its dependencies are listed under Use below.',
      '',
    );
  if (code.changes.length) lines.push('Changed settings:', '', bulleted(code.changes), '');
  if (code.ablationLines.length)
    lines.push('Switched off in TrainLoss, and here too:', '', bulleted(code.ablationLines), '');
  lines.push(
    '## Files',
    '',
    '```text',
    layoutTree(context.files),
    '```',
    '',
    '## Modules',
    '',
    bulleted([
      `\`${dir}/config.py\`: the checkpoint, the changed settings, the ablations and the training settings.`,
      `\`${dir}/model.py\`: \`load_tokenizer()\` and \`load_model()\`, for the checkpoint or a model a run saved.`,
      ...(changed
        ? [
            `\`${dir}/adapt.py\`: how an edited model takes over the checkpoint’s weights; the same code TrainLoss runs.`,
          ]
        : []),
      `\`${dir}/ablations.py\`: hooks that skip layers and switch off heads.`,
      `\`${dir}/data.py\`: a text file cut into blocks of tokens.`,
      `\`${dir}/train.py\`: ${code.causal ? 'next-token' : 'masked-token'} training with AdamW, a warmup and a cosine schedule.`,
      code.causal
        ? `\`${dir}/generate.py\`: the most likely next tokens for a text, then a continuation.`
        : `\`${dir}/embed.py\`: the vectors the model gives a text.`,
      `\`${dir}/runs.py\`: the device, a folder for each run and its metrics log.`,
    ]),
    '',
    ...(context.notebook
      ? [
          '## Notebook',
          '',
          `\`${context.notebook}\` goes through the model a step at a time: it loads the checkpoint${code.ablationLines.length ? ', switches off what the app switched off' : ''} and runs the sample text${code.causal ? ', then writes on from it and trains on `samples/train.txt`' : ''}. It holds its own copy of the code, so it runs without installing the package. Open it in TrainLoss or Jupyter.`,
          '',
        ]
      : []),
    '## Training runs',
    '',
    '`samples/train.txt` holds the text of the pass, so training runs as soon as the project is installed. Put your own text there, or point `--data` at another file.',
    '',
    'Each run makes a folder in `runs/` with `config.json` (its settings), `metrics.jsonl` (a line of JSON every few steps) and the trained model in `model/`. Open this folder in TrainLoss and its Runs view charts the metrics while training goes on.',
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

export function transformerProject(plan: TransformerProjectPlan): GeneratedProject {
  const { code } = plan;
  const pkg = plan.package;
  const run = runModule(plan);
  const runName = run.path.replace(/\.py$/, '');
  const modules: ProjectFile[] = [
    {
      path: '__init__.py',
      text: `"""${code.title}, written by TrainLoss."""

from .model import load_model, load_tokenizer

__all__ = ["load_model", "load_tokenizer"]
__version__ = "0.1.0"
`,
    },
    { path: 'config.py', text: configModule(plan) },
    { path: 'model.py', text: modelModule(plan) },
    ...(edited(code) ? [{ path: 'adapt.py', text: `${ADAPT_SOURCE.trimEnd()}\n` }] : []),
    { path: 'ablations.py', text: ABLATIONS_MODULE },
    { path: 'data.py', text: DATA_MODULE },
    { path: 'runs.py', text: RUNS_MODULE },
    { path: 'train.py', text: trainModule(plan) },
    run,
  ];
  return assemble(plan.layout, {
    title: code.title,
    folder: plan.folder,
    package: pkg,
    dependencies: ['torch>=2.2', 'transformers>=4.56', 'safetensors>=0.4'],
    scripts: [
      { name: 'train', module: 'train' },
      { name: runName, module: runName },
    ],
    modules,
    primary: 'model.py',
    tests: [{ path: 'test_project.py', text: testModule(plan) }],
    assets: [{ path: 'samples/train.txt', text: `${code.text.trim()}\n` }],
    notebook: plan.notebook
      ? {
          path: `notebooks/${pkg}.ipynb`,
          text: transformerNotebookJson(code, {
            trainText: '../samples/train.txt',
            note: code.causal
              ? `${NOTEBOOK_NOTE} Its training text is the project’s \`samples/train.txt\`.`
              : NOTEBOOK_NOTE,
          }),
        }
      : null,
    run: [
      { label: 'Train on samples/train.txt', command: `python -m ${pkg}.train` },
      code.causal
        ? { label: 'Continue the sample text', command: `python -m ${pkg}.generate` }
        : { label: 'Embed the sample text', command: `python -m ${pkg}.embed` },
    ],
    readme: plan.readme === false ? null : (context) => readme(plan, context),
  });
}
