import { ADAPT_SOURCE } from './adapt-source';
import { notebookCell as cell, notebookDocument, type NotebookCell } from './notebook';

/**
 * Code for a Hugging Face transformer as the model view has it: the checkpoint, or a copy
 * with edited settings that starts from the checkpoint's weights, with the same layer
 * skips and silenced heads the app's trace used.
 */

export interface TransformerCodePlan {
  title: string;
  /** Hub repository or local folder. */
  reference: string;
  /** Hub revision, when it is not the default branch. */
  revision: string | null;
  /** Configuration values that differ from the checkpoint's. */
  overrides: Record<string, unknown>;
  /** Layers to skip and heads to switch off, by layer index from 0. */
  ablations: { skip: number[]; heads: Record<string, number[]> };
  /** The text the pass ran. */
  text: string;
  /** Decoder models predict the next token; encoder models give hidden states. */
  causal: boolean;
  changes: string[];
  ablationLines: string[];
}

/** A JSON value written as a Python literal. */
export function pythonValue(value: unknown): string {
  if (value === null || value === undefined) return 'None';
  if (value === true) return 'True';
  if (value === false) return 'False';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : 'None';
  if (typeof value === 'string') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(pythonValue).join(', ')}]`;
  if (typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>).map(
      ([key, item]) => `${JSON.stringify(key)}: ${pythonValue(item)}`,
    );
    return `{${entries.join(', ')}}`;
  }
  return 'None';
}

function hasAblations(plan: TransformerCodePlan): boolean {
  return (
    plan.ablations.skip.length > 0 ||
    Object.values(plan.ablations.heads).some((heads) => heads.length > 0)
  );
}

const FIND_LAYERS = `def find_layers(model, count):
    """The module list that holds the transformer blocks."""
    for module in model.modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) == count:
            return module
    raise ValueError("Could not find the model's layers")`;

function edited(plan: TransformerCodePlan): boolean {
  return Object.keys(plan.overrides).length > 0;
}

/**
 * The engine's carry-over as a notebook cell. Its future import is dropped: it only works
 * at the top of a file, and the notebook also runs as one script.
 */
function adaptCode(): string {
  const source = ADAPT_SOURCE.replace(/^from __future__ import annotations\n\n/m, '').trimEnd();
  return `import torch\n\n\n${FIND_LAYERS}\n\n\n${source}`;
}

function loadCode(plan: TransformerCodePlan): string {
  const modelClass = plan.causal ? 'AutoModelForCausalLM' : 'AutoModel';
  const revision = plan.revision ? `, revision=${JSON.stringify(plan.revision)}` : '';
  const overrides = Object.entries(plan.overrides);
  const lines = [
    ...(overrides.length ? ['import copy'] : []),
    'import torch',
    `from transformers import ${modelClass}, AutoTokenizer`,
    '',
    `REFERENCE = ${JSON.stringify(plan.reference)}`,
    'device = "cuda" if torch.cuda.is_available() else "cpu"',
    '',
    `tokenizer = AutoTokenizer.from_pretrained(REFERENCE${revision})`,
  ];
  if (overrides.length) {
    lines.push(
      `trained = ${modelClass}.from_pretrained(REFERENCE${revision}, attn_implementation="eager")`,
      'config = copy.deepcopy(trained.config)',
      '# Settings changed in TrainLoss',
      ...overrides.map(([key, value]) => `config.${key} = ${pythonValue(value)}`),
      '',
      '# The edited model starts from the checkpoint’s weights, as in the app.',
      'torch.manual_seed(0)',
      `model = ${modelClass}.from_config(config, attn_implementation="eager", dtype=trained.dtype)`,
      'report = adapt_weights(',
      '    model,',
      '    find_layers(model, config.num_hidden_layers),',
      '    trained,',
      '    find_layers(trained, trained.config.num_hidden_layers),',
      '    config,',
      '    trained.config,',
      ')',
      'print(f"{report.copied} tensors copied, {report.reshaped} reshaped, {report.fresh} new")',
      'for note in report.notes:',
      '    print(note)',
      'del trained',
    );
  } else {
    lines.push(
      `model = ${modelClass}.from_pretrained(REFERENCE${revision}, attn_implementation="eager")`,
    );
  }
  lines.push(
    'model.to(device).eval()',
    'print(f"{sum(p.numel() for p in model.parameters()):,} parameters")',
  );
  return lines.join('\n');
}

function ablationCode(plan: TransformerCodePlan): string {
  const skip = plan.ablations.skip.slice().sort((a, b) => a - b);
  const heads = Object.entries(plan.ablations.heads)
    .filter(([, list]) => list.length)
    .map(([layer, list]) => `${layer}: ${pythonValue(list.slice().sort((a, b) => a - b))}`);
  // An edited model's notebook defines find_layers with the carry-over.
  return `${edited(plan) ? '' : `${FIND_LAYERS}\n\n\n`}ATTENTION_OUTPUTS = ("o_proj", "out_proj", "attn.c_proj", "attention.dense", "attention.output.dense")


def attention_output(layer):
    """The projection whose input holds each head's output side by side."""
    for name, module in layer.named_modules():
        if "mlp" not in name and any(name == path or name.endswith("." + path) for path in ATTENTION_OUTPUTS):
            return module
    raise ValueError("Could not find the attention output projection")


def skip_layer(layer):
    """The layer passes its input through unchanged."""
    held = {}

    def remember(module, args, kwargs):
        held["input"] = args[0] if args else kwargs["hidden_states"]

    def replace(module, args, kwargs, output):
        if isinstance(output, (tuple, list)):
            return type(output)([held["input"], *output[1:]])
        return held["input"]

    return [
        layer.register_forward_pre_hook(remember, with_kwargs=True),
        layer.register_forward_hook(replace, with_kwargs=True),
    ]


def silence_heads(layer, heads, head_count):
    """Zero the chosen heads' share of the attention output before it is projected."""

    def zero(module, args):
        values = args[0].clone()
        size = values.shape[-1] // head_count
        for head in heads:
            values[..., head * size : (head + 1) * size] = 0
        return (values, *args[1:])

    return [attention_output(layer).register_forward_pre_hook(zero)]


layers = find_layers(model, model.config.num_hidden_layers)
hooks = []
for index in ${pythonValue(skip)}:
    hooks += skip_layer(layers[index])
for index, heads in {${heads.join(', ')}}.items():
    hooks += silence_heads(layers[index], heads, model.config.num_attention_heads)
# To undo the ablations: for hook in hooks: hook.remove()`;
}

function runCode(plan: TransformerCodePlan): string {
  const lines = [
    `text = ${JSON.stringify(plan.text)}`,
    'inputs = tokenizer(text, return_tensors="pt").to(device)',
    'print(tokenizer.convert_ids_to_tokens(inputs["input_ids"][0]))',
    'with torch.no_grad():',
    '    out = model(**inputs)',
  ];
  if (plan.causal) {
    lines.push(
      '',
      '# The probabilities for the token after the text',
      'probs = out.logits[0, -1].float().softmax(-1)',
      'top = probs.topk(10)',
      'for prob, index in zip(top.values.tolist(), top.indices.tolist()):',
      '    print(f"{tokenizer.decode([index])!r:>20} {prob:.2%}")',
    );
  } else {
    lines.push('', 'print(out.last_hidden_state.shape)  # one vector per token');
  }
  return lines.join('\n');
}

function generateCode(): string {
  return `generated = model.generate(**inputs, max_new_tokens=30, do_sample=False)
print(tokenizer.decode(generated[0], skip_special_tokens=True))`;
}

/** Where a notebook sits: the training text's path from it, and a note for its introduction. */
export interface NotebookPlace {
  /** The training text, from the notebook's folder; train.txt beside it by default. */
  trainText?: string;
  note?: string;
}

function trainingCode(plan: TransformerCodePlan, trainText: string | undefined): string {
  // Parts an edit added start with their outputs at zero and have more to learn.
  const rate = edited(plan) ? '1e-4' : '2e-5';
  const where = trainText
    ? `# One example per line in ${trainText}.`
    : '# One example per line in train.txt, next to this notebook.';
  return `${where}
lines = [line for line in open(${JSON.stringify(trainText ?? 'train.txt')}, encoding="utf-8").read().splitlines() if line.strip()]
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

optimizer = torch.optim.AdamW(model.parameters(), lr=${rate})
model.train()
for epoch in range(1):
    for start in range(0, len(lines), 8):
        batch = tokenizer(lines[start : start + 8], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100  # no loss on padding
        loss = model(**batch, labels=labels).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if start % 80 == 0:
            print(f"step {start // 8}: loss {loss.item():.3f}")
model.eval()`;
}

function cells(plan: TransformerCodePlan, place: NotebookPlace = {}): NotebookCell[] {
  const intro = [
    `# ${plan.title}`,
    '',
    edited(plan)
      ? 'Written by TrainLoss from the model view. It builds the model with the settings changed below and starts it from the checkpoint’s trained weights, as the app does: tensors that keep their shape are copied, added layers, heads and units copy trained ones with the weights that write into the stream set to zero, and removed ones are dropped.'
      : 'Written by TrainLoss from the model view. It loads the checkpoint the app ran.',
  ];
  if (plan.changes.length)
    intro.push('', '**Changed settings:**', '', ...plan.changes.map((line) => `- ${line}`));
  if (plan.ablationLines.length)
    intro.push('', '**Ablations:**', '', ...plan.ablationLines.map((line) => `- ${line}`));
  if (place.note) intro.push('', place.note);
  const list: NotebookCell[] = [cell('markdown', intro.join('\n'))];
  if (edited(plan)) {
    list.push(
      cell(
        'markdown',
        '## Carrying the trained weights over\n\nThe code TrainLoss runs to start an edited model from the checkpoint.',
      ),
      cell('code', adaptCode()),
    );
  }
  list.push(cell('code', loadCode(plan)));
  if (hasAblations(plan)) {
    list.push(
      cell(
        'markdown',
        '## Ablations\n\nHooks that skip layers and switch off heads the way the app’s trace did.',
      ),
    );
    list.push(cell('code', ablationCode(plan)));
  }
  list.push(
    cell(
      'markdown',
      '## Running the sample text\n\nThe text the app ran in its pass. Put in your own to try another.',
    ),
    cell('code', runCode(plan)),
  );
  if (plan.causal) {
    list.push(
      cell('markdown', '## Writing on\n\nThe model adds the most likely token, again and again.'),
      cell('code', generateCode()),
    );
    list.push(
      cell('markdown', '## Training on your own text'),
      cell('code', trainingCode(plan, place.trainText)),
    );
  }
  return list;
}

/** The whole notebook as one Python script. */
export function transformerCode(plan: TransformerCodePlan): string {
  return `${cells(plan)
    .filter((entry) => entry.kind === 'code')
    .map((entry) => entry.source)
    .join('\n\n')}\n`;
}

export function transformerNotebookJson(plan: TransformerCodePlan, place?: NotebookPlace): string {
  return notebookDocument(cells(plan, place));
}
