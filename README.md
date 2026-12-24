<p align="center">
  <a href="https://trainloss.com/"><img src=".github/assets/banner.svg" alt="TrainLoss" width="100%"></a>
</p>

<h1 align="center">TrainLoss</h1>

<p align="center">
  <strong>The workbench for machine learning workloads</strong>
</p>

<p align="center">
  <a href="https://trainloss.com/">trainloss.com</a> ·
  <a href="https://trainloss.com/docs/">Docs</a> ·
  <a href="https://github.com/trainloss/trainloss/releases/latest">Releases</a> ·
  <a href="LICENSE">Apache-2.0</a>
</p>

TrainLoss is the workbench for machine learning workloads, from experiments on your own computer to training runs on cloud GPUs and clusters. It draws a model's layers in 3D, sends an input through them one step at a time with every number written out, runs notebooks, charts training runs while they write their logs, and works with an agent on your own Claude, ChatGPT or API account. It runs on Windows and Linux.

![The Pass view running SmolLM2-135M on the prompt "The capital of France is", at layer 6: the steps down the left and, above the model in 3D, each token with its vector, how far the layer moved it and the token the model would predict](apps/website/public/shots/pass.webp)

<details>
<summary><strong>What can TrainLoss do?</strong></summary>

Open any model from the Hugging Face Hub or a folder on your computer: transformers such as GPT-2, Llama, Mistral, Qwen, OLMo and BERT from their `config.json`, other checkpoints from their tensor names and shapes, and landmark models from the 1958 Mark I Perceptron to OLMo 2 1B.

<table>
<tr><td><b>Architecture in 3D</b></td><td>Draws a model's layers in 3D from its <code>config.json</code> and safetensors headers. Selecting a layer or a part shows its shapes, kernel, parameters and connections.</td></tr>
<tr><td><b>A pass you can follow</b></td><td>Sends an input through the model one step at a time, written onto the 3D view. Each step is plain arithmetic with every number, and any part can be zoomed into, down to a single number's products. Over the layers, each shows the token the model would predict if it stopped there. A transformer's calculation uses a small model of the same design trained on the text, and a slider steps through its training as the loss falls.</td></tr>
<tr><td><b>Weights and tokenizer</b></td><td>Colors every attention head and MLP unit by the norm of its weights, with each tensor's histogram and heat map. Splits text with the model's tokenizer stage by stage, down to each token's bytes and embedding row.</td></tr>
<tr><td><b>Edit and export</b></td><td>The architecture is editable beside the view, which rebuilds as you type, and layers, heads and units can be switched off. Export writes the model with the same changes as a Python project, with training and prediction scripts, tests and the weights it ran with, or as a notebook.</td></tr>
<tr><td><b>Search</b></td><td>Finds models, datasets and papers on the Hugging Face Hub and on your computer, with filters for size, task and license. Each model says which views it has in TrainLoss. A dataset's rows can be read and searched before any of it is downloaded into the project.</td></tr>
<tr><td><b>Papers</b></td><td>Lists the paper that introduced each model and the earlier work it built on. Open copies download on first use from arXiv, the publisher's open archive or the authors' page and open in the PDF viewer, where their text can be selected and copied.</td></tr>
<tr><td><b>Notebooks and terminal</b></td><td>Runs Jupyter notebooks on a local kernel, and Python files and shell commands in the project folder. A PyTorch model defined in a notebook or Python file opens in the model views under its own layer names.</td></tr>
<tr><td><b>Training runs</b></td><td>Charts <code>metrics.jsonl</code> files, Lightning CSV logs and Hugging Face Trainer folders while training writes to them. Run targets run files on other computers through commands such as <code>ssh</code> and fetch their logs.</td></tr>
<tr><td><b>Datasets</b></td><td>Shows the rows of a local dataset and counts its documents, characters, bytes and tokens, grouped by a field such as each document's source.</td></tr>
<tr><td><b>An agent that works the app</b></td><td>Reads project files, and edits them and runs commands after your approval. It also searches the Hugging Face Hub, downloads the models and datasets you approve, opens models in any view, changes an architecture, reads papers and turns a new paper into a model entry. Each project keeps its conversations, and a full conversation hands off to a new one.</td></tr>
<tr><td><b>Source control</b></td><td>Shows the Git changes, diffs and history of the open folder. Stage and commit, amend, reword, undo or fold commits that are not pushed, switch and create branches, and fetch, pull and push.</td></tr>
<tr><td><b>Project templates</b></td><td>Start a project that pretrains a Llama-style model or fine-tunes a model with the Hugging Face Trainer.</td></tr>
</table>

</details>

## Quick install

<table>
<tr>
  <td width="33%" align="center" valign="top">
    <a href="https://github.com/trainloss/trainloss/releases/latest"><img src=".github/assets/install-windows.svg" width="32" height="32" alt=""><br><strong>Windows</strong></a>
    <p>An installer for 64-bit Windows.</p>
    <a href="https://github.com/trainloss/trainloss/releases/latest"><strong>Download the installer →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="https://github.com/trainloss/trainloss/releases/latest"><img src=".github/assets/install-linux.svg" width="32" height="32" alt=""><br><strong>Linux</strong></a>
    <p>An AppImage for 64-bit Linux.</p>
    <a href="https://github.com/trainloss/trainloss/releases/latest"><strong>Download the AppImage →</strong></a>
  </td>
  <td width="33%" align="center" valign="top">
    <a href="#build-from-source"><img src=".github/assets/install-source.svg" width="32" height="32" alt=""><br><strong>Source</strong></a>
    <p>Build and run TrainLoss with Node.js and pnpm.</p>
    <a href="#build-from-source"><strong>Build from source →</strong></a>
  </td>
</tr>
</table>

### Windows

Download `TrainLoss-<version>-windows-x64.exe` from the [releases page](https://github.com/trainloss/trainloss/releases/latest) and run it. The installer asks where to install TrainLoss.

> [!NOTE]
> The installer is not code-signed yet, so Windows may show a SmartScreen warning before the installer runs. Check the file against the release's `SHA256SUMS.txt` first, as shown under [Check a download](#check-a-download).

### Linux

Download `TrainLoss-<version>-linux-x86_64.AppImage` from the [releases page](https://github.com/trainloss/trainloss/releases/latest), make it executable and run it:

```sh
chmod +x TrainLoss-*-linux-x86_64.AppImage
./TrainLoss-*-linux-x86_64.AppImage
```

### Python

Notebooks and the views of Hugging Face models run in a Python engine, which needs Python 3.10 or later. The landmark networks run without it. TrainLoss does not include Python: it uses the interpreter set under Python in Settings, a `.venv`, `venv` or `env` folder in the project, or `py -3`, `python3` or `python` on your PATH, and offers to install a package such as `torch` when a feature needs it.

### Check a download

Every release has a `SHA256SUMS.txt` with the checksum of each file. On Linux, run this in the folder with the downloads:

```sh
sha256sum -c SHA256SUMS.txt --ignore-missing
```

On Windows, compare the hash this prints with the line for the installer in `SHA256SUMS.txt`:

```powershell
Get-FileHash .\TrainLoss-*-windows-x64.exe -Algorithm SHA256
```

The AppImage and `SHA256SUMS.txt` are also signed. A checksum shows that a download is complete, and a signature shows that it comes from the TrainLoss maintainers. With GnuPG, import the [release key](https://trainloss.com/release-key.asc) once, then check the AppImage with its `.asc` file from the releases page in the same folder:

```sh
curl -fsS https://trainloss.com/release-key.asc | gpg --import
gpg --verify TrainLoss-*-linux-x86_64.AppImage.asc
```

GnuPG should report a good signature from "TrainLoss release signing key" and this primary key fingerprint:

```text
0DD5 F058 8018 C127 2E65  2362 A76B 5BD4 2394 820C
```

It also warns that the key is not certified. That is expected, because you have not signed the key yourself.

---

## Getting started

1. **Open a project.** Open folder, in the Explorer, opens a folder on your computer. New project creates one from a template.
2. **Open a model.** The Models view lists the landmark models, model folders in the project and downloaded models. Search, in the activity bar, finds others on the Hugging Face Hub, along with datasets and papers.
3. **Follow a pass.** Pick Pass in the switcher at the top left of the 3D view, type a prompt for a language model, and press Run. The arrows, or the Left and Right keys, move between steps.
4. **Connect the agent.** Add an account under Connections in Settings, then open the agent from the activity bar or the Agent tab beside a model.

**[Full documentation →](https://trainloss.com/docs/getting-started/)**

---

## Quick reference

| Action                                    | How                                                                                                                                       |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Search models, datasets and papers        | Ctrl+K, or the magnifying glass in the activity bar.                                                                                      |
| Step through a pass                       | The arrows, or the Left and Right keys. Home goes back to the first step.                                                                 |
| Play or pause a pass                      | Space, or the play button. The loop button keeps it playing.                                                                              |
| Look inside a part                        | Click it in the 3D view, use the zoom button beside a step, or click an underlined number.                                                |
| Connect an account                        | Connections in Settings: a Claude or ChatGPT plan through Claude Code or Codex, or an Anthropic, OpenAI, Gemini or OpenAI-compatible key. |
| Start a new conversation                  | `/new`                                                                                                                                    |
| Carry the work over to a new conversation | `/handoff`                                                                                                                                |
| Shrink a conversation to a summary        | `/compact`                                                                                                                                |
| See how full the context is               | `/context`                                                                                                                                |
| Attach a paper to a message               | The speech bubble beside a paper, Ask the agent in the PDF viewer, or the paper clip.                                                     |
| Open an earlier conversation              | The clock button at the top of the agent panel.                                                                                           |

---

## Documentation

All documentation lives at **[trainloss.com/docs](https://trainloss.com/docs/)** and in the [`docs`](docs) folder:

| Section                                                        | What's covered                                                                                                                                     |
| -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| [Getting started](https://trainloss.com/docs/getting-started/) | Opening a project, setting up Python, search and downloads, the model views, a pass, edits and export, training runs, the agent and source control |
| [Run targets](https://trainloss.com/docs/run-targets/)         | The targets file, command templates, running a file on another computer and fetching its runs                                                      |
| [Memory use](https://trainloss.com/docs/memory/)               | How much memory TrainLoss uses on Windows and Linux, and how to repeat the measurement                                                             |
| [Extending TrainLoss](https://trainloss.com/docs/extending/)   | Agent services, agent tools, training log formats and engine methods                                                                               |

---

## Build from source

Building TrainLoss needs Node.js 22.12 or later and pnpm 10.

```sh
pnpm install        # install the dependencies
pnpm dev            # build the app and open it with live reloading
pnpm dist           # build an installer for this operating system in apps/desktop/release
pnpm test           # run the tests of every package
```

<details>
<summary><strong>Repository layout</strong></summary>

| Folder            | Contents                                                                                                                                                                                                                 |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `apps/desktop`    | The Electron app: main process, preload script and React interface.                                                                                                                                                      |
| `apps/website`    | The product website, exported as static HTML by Next.js.                                                                                                                                                                 |
| `packages/models` | Architecture specs, layered network descriptions, parameter counts, tensor roles, the landmark catalogs and papers, the pass engine for layered networks, edits, code generation and the reader for models in notebooks. |
| `packages/viz`    | The Three.js views of architecture, weights, tokenization and inference.                                                                                                                                                 |
| `python`          | `trainloss-engine`, the Python process behind the model views, notebooks and datasets.                                                                                                                                   |
| `templates`       | The project templates.                                                                                                                                                                                                   |
| `docs`            | The documentation, which the website also publishes.                                                                                                                                                                     |

</details>

---

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Everyone who takes part in the project agrees to the [Code of Conduct](CODE_OF_CONDUCT.md).

---

## Community

- [Issues](https://github.com/trainloss/trainloss/issues): bug reports and feature requests
- [Security](SECURITY.md): how to report a vulnerability privately
- [Changelog](https://trainloss.com/changelog/): what changed in each release

---

## License

TrainLoss is licensed under the [Apache License 2.0](LICENSE). The licenses of the libraries built into the app are in its `resources/licenses` folder.
