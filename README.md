# TrainLoss

TrainLoss is the workbench for machine learning workloads, from experiments on your own computer to training runs on cloud GPUs and clusters. It runs on Windows and Linux.

![The Inference view running SmolLM2-135M on the prompt "The capital of France is", with the next-token probabilities beside a 3D model of its 30 layers](apps/website/public/shots/inference.webp)

## Features

| Feature           | Description                                                                                                                                                                                                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Architecture view | Draws a model's layers in 3D: transformers from `config.json` and safetensors headers, other architectures from their tensor names and shapes. Opens model folders and Hugging Face Hub repositories, and includes landmark networks from the 1958 Mark I Perceptron on. |
| Weights view      | Colors every attention head and MLP unit by the norm of its weights.                                                                                                                                                                                                     |
| Tokenizer view    | Splits text with the model's tokenizer and shows each token's ID, UTF-8 bytes, merges and embedding row.                                                                                                                                                                 |
| Inference view    | Runs a prompt through the model and shows the next-token probabilities, the attention of each head and the prediction at each layer.                                                                                                                                     |
| Datasets view     | Counts the documents, characters, bytes and tokens of a local dataset, grouped by a field such as each document's source.                                                                                                                                                |
| Notebooks         | Runs Jupyter notebooks on a local kernel.                                                                                                                                                                                                                                |
| Terminal          | Runs Python files and shell commands in the project folder.                                                                                                                                                                                                              |
| Runs view         | Charts `metrics.jsonl` files, Lightning CSV logs and Hugging Face Trainer folders while training writes to them.                                                                                                                                                         |
| Project templates | Start a project that pretrains a Llama-style model or fine-tunes a model with the Hugging Face Trainer.                                                                                                                                                                  |
| Agent             | Reads project files, and edits them and runs commands after your approval. Works with an API key for Anthropic, OpenAI, Google Gemini or an OpenAI-compatible endpoint.                                                                                                  |
| Run targets       | Runs files on other computers through commands such as `ssh`, and fetches their logs to the Runs view.                                                                                                                                                                   |

## Requirements

- Node.js 22.12 or later and pnpm 10, to build TrainLoss.
- Python 3.10 or later, for the model views, notebooks and inference. TrainLoss does not include Python.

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

| Folder            | Contents                                                                                                    |
| ----------------- | ----------------------------------------------------------------------------------------------------------- |
| `apps/desktop`    | The Electron app: main process, preload script and React interface.                                         |
| `apps/website`    | The product website, exported as static HTML by Next.js.                                                    |
| `packages/models` | Architecture specs, layered network descriptions, parameter counts, tensor roles and the landmark catalogs. |
| `packages/viz`    | The Three.js views of architecture, weights, tokenization and inference.                                    |
| `python`          | `trainloss-engine`, the Python process behind the model views, notebooks and datasets.                      |
| `templates`       | The project templates.                                                                                      |
| `docs`            | The documentation, which the website also publishes.                                                        |

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Everyone who takes part in the project agrees to the [Code of Conduct](CODE_OF_CONDUCT.md).

Report security vulnerabilities as described in [SECURITY.md](SECURITY.md).

## License

TrainLoss is licensed under the [Apache License 2.0](LICENSE).
