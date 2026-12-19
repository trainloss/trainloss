# TrainLoss

TrainLoss is the workbench for machine learning workloads, from experiments on your own computer to training runs on cloud GPUs and clusters. It runs on Windows and Linux.

![The Pass view running SmolLM2-135M on the prompt "The capital of France is", at layer 6: the steps down the left and, above the model in 3D, each token with its vector, how far the layer moved it and the token the model would predict](apps/website/public/shots/pass.webp)

## Features

| Feature           | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Architecture view | Draws a model's layers in 3D: transformers from `config.json` and safetensors headers, other architectures from their tensor names and shapes. Opens model folders and Hugging Face Hub repositories, and includes landmark networks from the 1958 Mark I Perceptron on.                                                                                                                                                                                                                                                                     |
| Pass view         | Sends an input through the model one step at a time, over the 3D view: the step it is at lights up and the camera follows it. Inputs are a digit or a picture for vision networks, a word for NETtalk, a sentence for translation models and a prompt for language models, which appears as tokens where the model reads them. Each step is written out as plain arithmetic with every number, and any part can be zoomed into, down to a single number's products: a layer, a head, an MLP unit, a filter's window or the gates of an LSTM. |
| Weights view      | Colors every attention head and MLP unit by the norm of its weights, and shows each tensor's values as a histogram and a heat map. For the landmark networks it draws each convolution's filters on its maps and the kernels and weight matrices of each layer.                                                                                                                                                                                                                                                                              |
| Tokenizer view    | Splits text with the model's tokenizer and shows each stage, from words and spaces to vocabulary pieces and IDs, with each token's bytes and embedding row.                                                                                                                                                                                                                                                                                                                                                                                  |
| Model panel       | Beside the 3D view: the parameter count, the architecture to edit (the view rebuilds as you type), layers and units to skip or switch off, and Export, which writes the model with the same changes as a Python project (a package with training and prediction scripts, tests and the weights it ran with) or as a notebook. The agent opens as a tab in the same panel.                                                                                                                                                                    |
| Papers            | Lists the paper that introduced each landmark model and the earlier work it built on, in the model panel.                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Datasets view     | Counts the documents, characters, bytes and tokens of a local dataset, grouped by a field such as each document's source.                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Notebooks         | Runs Jupyter notebooks on a local kernel. A PyTorch model defined in a notebook or Python file opens in the model views under its own layer names.                                                                                                                                                                                                                                                                                                                                                                                           |
| PDF viewer        | Opens PDFs in the project with page thumbnails, zoom, fit to width or page, and rotation.                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Terminal          | Runs Python files and shell commands in the project folder.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Source control    | Shows the Git changes, diffs and history of the open folder. Stage and commit, amend, reword or undo commits that are not pushed, fold several into one, switch and create branches, and fetch, pull and push. A pull over uncommitted changes asks what to do with them, and a merge stopped by conflicts can be finished or aborted.                                                                                                                                                                                                       |
| Runs view         | Charts `metrics.jsonl` files, Lightning CSV logs and Hugging Face Trainer folders while training writes to them.                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Project templates | Start a project that pretrains a Llama-style model or fine-tunes a model with the Hugging Face Trainer.                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Agent             | Reads project files, and edits them and runs commands after your approval. Runs on a Claude or ChatGPT plan through Claude Code or Codex, or on an API key for Anthropic, OpenAI, Google Gemini or an OpenAI-compatible server. Several accounts can be connected, and each conversation picks one.                                                                                                                                                                                                                                          |
| Conversations     | Keeps each project's conversations with the agent. As a conversation's context fills, a new one starts from a handoff that carries your standing instructions and where the work stands, or you choose what happens. `/new`, `/handoff`, `/compact` and `/context` manage them by hand.                                                                                                                                                                                                                                                      |
| Run targets       | Runs files on other computers through commands such as `ssh`, and fetches their logs to the Runs view.                                                                                                                                                                                                                                                                                                                                                                                                                                       |

## Requirements

- Node.js 22.12 or later and pnpm 10, to build TrainLoss.
- Python 3.10 or later, for notebooks and for Hugging Face models in the model views. The landmark networks run without it. TrainLoss does not include Python.

## Build and run

```sh
pnpm install
pnpm dev
```

`pnpm dev` builds the app and opens it with live reloading. `pnpm dist` builds an installer for the current operating system in `apps/desktop/release`.

## Documentation

- [Getting started](docs/getting-started.md)
- [Run targets](docs/run-targets.md)
- [Extending TrainLoss](docs/extending.md)
- [Memory use](docs/memory.md)

## Repository layout

| Folder            | Contents                                                                                                                                                                                                                 |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `apps/desktop`    | The Electron app: main process, preload script and React interface.                                                                                                                                                      |
| `apps/website`    | The product website, exported as static HTML by Next.js.                                                                                                                                                                 |
| `packages/models` | Architecture specs, layered network descriptions, parameter counts, tensor roles, the landmark catalogs and papers, the pass engine for layered networks, edits, code generation and the reader for models in notebooks. |
| `packages/viz`    | The Three.js views of architecture, weights, tokenization and inference.                                                                                                                                                 |
| `python`          | `trainloss-engine`, the Python process behind the model views, notebooks and datasets.                                                                                                                                   |
| `templates`       | The project templates.                                                                                                                                                                                                   |
| `docs`            | The documentation, which the website also publishes.                                                                                                                                                                     |

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Everyone who takes part in the project agrees to the [Code of Conduct](CODE_OF_CONDUCT.md).

Report security vulnerabilities as described in [SECURITY.md](SECURITY.md).

## License

TrainLoss is licensed under the [Apache License 2.0](LICENSE).
