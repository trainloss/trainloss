# Getting started

This page covers the first steps in TrainLoss: opening a project, setting up Python and looking inside a model.

## Open a project

A project is a folder on your computer. Open folder, in the Explorer, opens an existing folder. New project creates a folder from a template:

- **Pretrain a Llama-style model** trains a decoder-only transformer from random weights.
- **Fine-tune a model with the Trainer** continues training a model from the Hugging Face Hub on your text.

The Explorer lists the project's files. Notebooks open in the notebook editor, and other files open in the code editor. Run Python file, in the editor tab bar, runs the open file in the terminal.

## Set up Python

The model views, notebooks and the Inference view run in a Python engine that TrainLoss starts when a feature needs it. The engine needs Python 3.10 or later. TrainLoss uses the first of these interpreters that it finds:

1. The interpreter path set under Python in Settings.
2. A virtual environment in the project, in a folder named `.venv`, `venv` or `env`.
3. `py -3` or `python` on Windows, and `python3` or `python` on macOS and Linux.

On macOS and Linux, when TrainLoss is not started from a terminal, it reads PATH from your login shell, so it finds the Python that your terminal finds.

When a feature needs a package that the interpreter lacks, such as `torch` or `tokenizers`, TrainLoss offers to install it.

## Look inside a model

The Models view lists landmark models from the 1958 Mark I Perceptron to OLMo 2 1B, model folders in the project and models in the Hugging Face cache. Enter a repository name, such as `HuggingFaceTB/SmolLM2-135M`, to open a model from the Hub.

A transformer language model opens in up to four views:

| View         | Needs                       | Shows                                                                 |
| ------------ | --------------------------- | --------------------------------------------------------------------- |
| Architecture | `config.json`               | Every layer in 3D, with the parameter count by component.             |
| Weights      | Safetensors files           | The weight norm of every attention head and MLP unit.                 |
| Tokenizer    | Tokenizer files             | How text splits into tokens, with each token's ID, bytes and merges.  |
| Inference    | Safetensors and a tokenizer | Next-token probabilities, attention and the prediction at each layer. |

Other architectures open in the Architecture view:

- **Landmark networks from before transformer language models**, such as LeNet-5, AlexNet, ResNet-50 and the 2017 Transformer, are drawn from the layer sizes their papers give. Selecting a layer shows its shapes, kernel, parameters and connections.
- **Any other model with safetensors weights**, such as a ResNet or a vision transformer from the Hub, is drawn from its tensor names and shapes. Each repeated block becomes a column, and modules appear in the order their names suggest.

## Track training runs

The Runs view lists training logs in the project: `metrics.jsonl` files, `metrics.csv` files from Lightning and output folders of the Hugging Face Trainer. Opening a run charts every metric it logs, and the charts follow the files while training writes to them.

A `metrics.jsonl` file holds one JSON object per line. Numeric fields become charts, and the `step` field, when present, sets the x axis:

```json
{"step": 100, "loss": 3.42, "lr": 0.0006}
{"step": 100, "eval/loss": 3.51}
```

## Use the agent

The agent panel opens from the activity bar. It needs a provider and an API key, which you add under Agent in Settings. The agent reads files in the project, edits them, runs commands, and summarizes models and training runs. Every file change and command waits for your approval.
