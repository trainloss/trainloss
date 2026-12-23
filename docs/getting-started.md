# Getting started

This page covers the first steps in TrainLoss: opening a project, setting up Python, finding models and datasets, and looking inside a model.

## Open a project

A project is a folder on your computer. Open folder, in the Explorer, opens an existing folder. New project creates a folder from a template:

- **Pretrain a Llama-style model** trains a decoder-only transformer from random weights.
- **Fine-tune a model with the Trainer** continues training a model from the Hugging Face Hub on your text.

The Explorer lists the project's files. Notebooks open in the notebook editor, PDFs in the PDF viewer, and other files in the code editor. Run Python file, in the editor tab bar, runs the open file in the terminal.

The PDF viewer shows page thumbnails down the side and draws pages as they scroll into view. Zoom with the buttons or Ctrl and the mouse wheel, fit the page width or the whole page, rotate the pages, or show the file in its folder. Ctrl+F finds text on every page. The viewer reloads when the file changes on disk, and stays where it was.

## Set up Python

Notebooks and the views of Hugging Face models run in a Python engine that TrainLoss starts when a feature needs it. The landmark networks run inside TrainLoss without it. The engine needs Python 3.10 or later. TrainLoss uses the first of these interpreters that it finds:

1. The interpreter path set under Python in Settings.
2. A virtual environment in the project, in a folder named `.venv`, `venv` or `env`.
3. `py -3` or `python` on Windows, and `python3` or `python` on macOS and Linux.

On macOS and Linux, when TrainLoss is not started from a terminal, it reads PATH from your login shell, so it finds the Python that your terminal finds.

When a feature needs a package that the interpreter lacks, such as `torch` or `tokenizers`, TrainLoss offers to install it.

## Find models, datasets and papers

Search opens from the magnifying glass in the activity bar or with Ctrl+K (Cmd+K on macOS). It looks through the Hugging Face Hub and what is on this computer, and lists what is on this computer first. Type a name or a topic, or paste an address from huggingface.co or arxiv.org. The arrow keys move through the results, and Enter opens the one that is selected.

### Models

The filters narrow the results by size, task and license. At first the list holds the models TrainLoss can open and leaves out converted copies, such as GGUF files. The first filter changes that, either to every model or to only those that run in the Pass view.

A model's page shows what works in TrainLoss, view by view, with the reason when something does not. Below are the architecture, the license, the files and the model card, with links to the model it was made from, its training data and its papers.

Open reads the model from the Hub: its configuration, and parts of its weights as the views need them. Download puts the whole model in the Hugging Face cache, where Transformers and other tools find it too. A downloaded model is read from the disk and works without a connection.

### Datasets

A dataset's page shows its rows. Choose a split, search the rows for a text, or go to a row by its number. Pictures show in the table, and a click on a row shows all of it. The filters narrow the results by the number of rows, contents, task, language and license.

Download asks which splits to take and how much of each. For a large dataset it suggests the first 2 GB of the training split, with the validation or test split when that is small. The files go to the `data` folder of the project, or to another folder you choose, as Parquet files with a README that names the source and the license. In a project, a `.gitignore` beside them keeps the data out of commits.

The project templates read the folder as it is. In a pretraining project:

```sh
python prepare.py data/TinyStories
```

Open shows the downloaded rows, the length of the documents and, with a tokenizer chosen, the number of tokens.

### Papers

Without a search, Papers lists what is trending on Hugging Face. A paper's page has its abstract and the models and datasets that cite it. Open PDF downloads the paper from arXiv and shows it in the PDF viewer, and Ask the agent attaches it to your next message.

### Downloads

The status bar shows how far downloads are. Its list can cancel one, which removes what had arrived, or continue one that was cut short from where it stopped. Every file is checked against the checksum the Hub gives for it.

Some repositories are private, or gated: their authors decide who gets access. For these, add your Hugging Face token under Connections in Settings. The token is sent to Hugging Face and to no other server.

TrainLoss follows the environment variables of the Hugging Face libraries: `HF_HOME` or `HF_HUB_CACHE` for the folder of downloaded models, and `HF_ENDPOINT` for a mirror, which then takes the place of huggingface.co in everything above.

## Look inside a model

The Models view lists landmark models from the 1958 Mark I Perceptron to OLMo 2 1B, model folders in the project and downloaded models. Type a repository name, such as `HuggingFaceTB/SmolLM2-135M`, in its search field and press Enter to open a model from the Hub.

A model opens in a 3D view with the model panel beside it. The switcher at the top left of the view picks what it shows; the Tokenizer view is for language models.

| View         | Shows                                                                                                                                                                                                                                                                 |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Architecture | The layers in 3D. Selecting a layer or a part shows its shapes, kernel, parameters and connections in the model panel.                                                                                                                                                |
| Weights      | The trained values in 3D. For the landmark networks: each convolution's filters drawn on its maps, and each unit colored by the size of its incoming weights. For transformers: the weight norm of every head and MLP unit, and each tensor's histogram and heat map. |
| Tokenizer    | How text splits into tokens, stage by stage, with each token's ID, bytes and embedding row.                                                                                                                                                                           |
| Pass         | An input sent through the model one step at a time, written straight onto the 3D view with no panels: the input and the run and playback controls along the top, and the calculation of the current step along the bottom, with the whole model between them.         |

The model panel holds the parameter count by component, the architecture, export, the checkpoint and the papers behind the model. The agent opens as a second tab in the same panel, so the 3D view keeps its size.

### Read the papers

Papers in the model panel lists the paper that introduced the model and the earlier work it built on. A title that is a link opens the paper in the PDF viewer. TrainLoss does not ship the papers: the first time one opens, it is downloaded from its open copy on arXiv, the publisher's open archive or the authors' page, and kept in TrainLoss's data folder for next time. Papers with no open copy, such as the oldest journal articles, say so and keep their DOI for finding them in a library.

The speech bubble beside a paper, or Ask the agent in the PDF viewer's toolbar, attaches the paper to your next message.

### Follow a pass

Each landmark network starts from an input like the one its authors used: a handwritten digit for LeNet, a printed letter for the Mark I Perceptron, a word for NETtalk, simple pictures for AlexNet, VGG-16 and ResNet-50, and a sentence with its translation for the sequence-to-sequence model and the 2017 Transformer. Draw your own digit or letter, paint a picture, open an image file or type your own text, and save an input under a name to use it again. For a language model, the text you type appears as tokens where the model reads them, before it runs; Run, or Enter, sends it through. The model loads while the Pass view is open, so Run only sends the text through. A model from the Hub that is not on this computer yet is downloaded first, on the first run. A text run before with the same model and settings comes back at once from a store on disk, even after TrainLoss restarts. The store keeps up to 512 MB and drops the passes used least recently.

The 3D view shows the whole model from the side while the pass moves through it: the step it is at lights up and the layers it has not reached wait in the dark. Each step of a layered network draws its output on its layer, maps on the panels and values on the units. A short note above the part the pass is at names the step; at the end it shows how likely each answer is. The crosshair button makes the camera move in on each step instead.

A pass waits at its first step. The arrows, or the Left and Right keys, move between steps; Home goes back to the first, Space plays and pauses, and the loop button keeps the pass playing until you stop it.

The calculation along the bottom writes the current step out as plain arithmetic: the input, then each step with its numbers put in, line by line, and the output. Every number is written out, with nothing left out. Click a step's title to see why it is done and the rule it applies. Drag the line along the top of the calculation to give it more or less of the view; for a layered network, the line beside the input and the steps on the left drags the same way. Double-click a line to put it back. The model frames in the space they leave.

Any part can be zoomed into: click it in the 3D view, use the zoom button beside a step, or click an underlined number. The view then shows only that part, its steps replace the model's, and its calculation goes into more detail. Parts open into smaller parts down to single numbers, each a sum of products written out in full:

- A transformer opens into its embedding, its layers and its output. A layer opens into its norms, its attention and its MLP; attention into each head, with the query, keys and values, the rotation of rotary models, the scores and the softmax; the MLP into each unit; and any number into the products of its weighted sum. The numbers follow the token you choose in the calculation.

A real transformer's vectors hold hundreds of numbers, too many to follow by hand. So a transformer's calculation is written with a small model of the same design: the same layers, the same kind of norm, attention, MLP and position, but vectors of a few numbers, two heads and a vocabulary of the text's tokens and the tokens the real model thought likeliest to come next. TrainLoss trains it on the text in a moment, the first time the text runs, trying the smallest vector first and growing it until the small model predicts every next token (an encoder such as BERT learns to fill in hidden tokens). The icon after the calculation's title says how its sizes compare with the real model's.

The Training step slider picks the small model's weights from any step of that training. At step 0 the weights are where training started and the predictions are poor; step by step they come closer to the trained weights, the calculation's numbers change with them, and the loss written out at the end of the model's calculation falls.

- A layered network opens into its layers, one map or position at a time, and any value into its calculation: a filter's window with every product, a pooling window, a norm's mean and variance, a recurrent unit's gates, the stages inside a ResNet block, or a Transformer layer's attention, layer norms and feed-forward network. Clicking a place on a painted map opens that value, and the numbers a calculation reads open the values of the layer before, so a result can be followed back to the input.

The trail above the calculation goes back up. In a layered network, a map or unit being looked at can be switched off from the calculation.

LeNet-5 and the 1989 LeNet run with weights trained by TrainLoss on MNIST, and the Mark I Perceptron with weights trained ahead of time by the perceptron rule; all three ship with the app. The other landmark networks run with fixed untrained weights, seeded so that every pass gives the same numbers. Hugging Face models run with their checkpoint in the Python engine.

### Edit and export

The architecture in the model panel is editable. The 3D view keeps its camera as you change it: added layers, heads and units grow in, and removed ones shrink away. For a transformer, change the layers, heads, widths and other settings; for a layered network, select a layer to change its settings, skip it, switch off some of its units, add a layer after it or remove it. Changes apply to a copy of the model, which starts from the trained weights. In a transformer, tensors that keep their shape are copied, and added layers, heads and feed-forward units copy trained ones with the weights that write into the stream at zero, so the model still predicts what the checkpoint does; removed ones are dropped, and a changed width keeps what fits and predicts differently. In a layered network with trained weights, a resized layer keeps its weights the same way, and an added layer starts untrained. Skipping a layer passes its input straight through, and switching off units or heads sets their outputs to zero. Reset returns to the published design.

Export, in the model panel, writes the model as it stands, with every change: PyTorch for a layered network, or Hugging Face Transformers for a transformer.

Generate project writes a Python project. The model becomes a package with one module for each part:

- `model.py`: the network, with the app's layer names, so its weights load.
- `layers.py`: layers PyTorch lacks.
- `config.py`: sizes, file locations and training settings.
- `data.py`: the dataset the paper used, or your own examples.
- `train.py`: the training loop.
- `predict.py`, or `generate.py` for a transformer: runs the model.
- `runs.py`, `weights.py`: shared helpers for runs and for saving weights.

The project also holds tests, a README with the commands, and the weights and input the app ran with, so `predict` gives the answer the pass showed. Each training run writes `metrics.jsonl` to a folder in `runs/`, which the Runs view charts as it goes. An edited transformer starts from the checkpoint's weights with the same code the app uses.

Where the project goes depends on what is open:

- **No folder open:** choose a location. An empty folder holds the project; any other folder gets a new folder for it. The project then opens as the workspace.
- **An empty folder open:** the project can fill it.
- **Any other folder open:** a new folder inside it.
- **A Python project open** (one with `pyproject.toml`, `setup.py`, `setup.cfg`, `requirements.txt` or a `Pipfile`): the model can be added as a package under `src/` or at the top. Its tests go in `tests/`. The project's own files are not changed, and the README lists the dependencies to add.
- **In every case:** somewhere else, chosen in a dialog.

Names that clash with files already there are reported before anything is written.

Create notebook saves a notebook in `notebooks/` in the open folder, with the same weights and input.

### Models in your own code

When a notebook or Python file defines a PyTorch model, a bar above the code names it. Select the name to open the model in the same view, under the layer names from your code. TrainLoss follows `__init__` and `forward` without running them, through loops and blocks made from your own classes. Sizes come from the code that makes the model, a configuration class or default arguments. The input shape comes from a `torch.randn` call, a dataset such as MNIST or CIFAR-10, or the sizes of the layers. TrainLoss also recognizes torchvision models such as `resnet50()` and Hugging Face models loaded with `from_pretrained`.

Blocks of attention and feed-forward layers are drawn as a transformer stack. Shortcuts, side branches and layers such as `Conv1d` and `ConvTranspose2d` are not drawn. A note names what is left out, and compares the number of parameters in your code with the number drawn.

Other models open in the Architecture view only:

- **Any other model with safetensors weights**, such as T5, a ResNet or a vision transformer from the Hub, is drawn from its tensor names and shapes. Each repeated block becomes a column, and modules appear in the order their names suggest.

## Track training runs

The Runs view lists training logs in the project: `metrics.jsonl` files, `metrics.csv` files from Lightning and output folders of the Hugging Face Trainer. New runs are added as they start. Opening a run charts every metric it logs, and the charts follow the files while training writes to them. Where a metric is NaN or infinite, its line stops and the steps are marked in red.

A `metrics.jsonl` file holds one JSON object per line. Numeric fields become charts, and the `step` field, when present, sets the x axis:

```json
{"step": 100, "loss": 3.42, "lr": 0.0006}
{"step": 100, "eval/loss": 3.51}
```

## Use the agent

The agent panel opens from the activity bar. While a model is open, the agent opens as a tab in the model panel. The agent reads files in the project, edits them, runs commands, and summarizes models and training runs. Every file change and command waits for your approval.

### Connect an account

The agent runs on a connection, which you add under Connections in Settings:

- **Claude** and **ChatGPT** plans run through Claude Code and Codex, which must be installed on the computer. Adding one opens the sign-in page in your browser. The CLI keeps the sign-in in a folder of the connection's own, so several accounts of one service can be connected side by side. A connection can instead use the sign-in the CLI already has on the computer.
- **Anthropic API**, **OpenAI API** and **Gemini API** take an API key, which the operating system stores encrypted.
- **OpenAI-compatible server** takes a base URL, such as a server running on this computer, and a key if the server needs one.

The first connection becomes the default. The account and model under the message box choose where the next message goes. A conversation can move to another connection at any point, and the connection it moves to receives the conversation so far.

### Conversations

Each project keeps its conversations with the agent. The clock button at the top of the agent panel lists them, and any of them can be opened again.

As a conversation grows, it fills the model's context window. Auto conversations, under Agent in Settings, decides what happens:

- **Auto**: once a reply leaves the conversation past 45% of the window, the same connection writes a handoff, and the next message starts a new conversation from it. The handoff carries the standing instructions you gave, in your own words, and where the work stands. The top of the new conversation shows what it continued from.
- **Ask**: a message that would go on past the limit you set waits, and you choose to continue, compact the conversation, start a new one or hand off.
- **Off**: conversations go on until you change them.

In every mode the message box takes `/new` to start a new conversation, `/handoff` to start one that carries the work over, `/compact` to shrink the conversation to a summary and `/context` to show how full it is. The bar beside the account shows the same and offers the same actions.

### Ask about a paper

Attached papers show above the message box. The paper clip beside the account attaches more: any PDF open in a tab, or a paper behind the open model. The agent reads each attached paper, page by page, before it answers; equations and tables reach it as plain text.

### Let the agent work TrainLoss

Besides the project's files, the agent has tools for TrainLoss itself. It lists the models, reads what is open, opens a model in any view, searches the Hugging Face Hub, looks at the rows of a dataset, and reads and opens papers without asking. Downloading a model or a dataset, changing a model's architecture, resetting it, and saving or deleting a model entry wait for your approval, like file changes. A changed architecture shows in the model panel, where Reset takes it back.

These tools work on every connection. Claude Code and Codex reach them through a server TrainLoss runs on this computer for the length of each reply, open only to that reply.

### Add a model from its paper

For a model TrainLoss does not have, give the agent its paper: attach the PDF, or name its arXiv number, and ask for a model entry. The agent reads the paper, writes the entry in the same form as the built-in models (the architecture, who released it and when, the training data and the papers behind it) and saves it after your approval. TrainLoss checks every field, and the entry is not saved until it passes.

The entry is listed under Your models in the Models view and opens like the built-in models: the architecture in 3D, the parameter count and the papers, which open in the PDF viewer. A network entry runs in the Pass view with seeded weights and exports as a Python project. A transformer entry whose paper names released weights on the Hugging Face Hub also gets the Weights, Tokenizer and Pass views of that checkpoint; TrainLoss checks that the checkpoint's `config.json` matches the entry before saving it. Right-click an entry to delete it.

## Use source control

The Source control view in the activity bar shows the Git repository of the open folder, or creates one. It lists conflicts, staged changes and other changes, opens each as a diff, and stages, unstages or discards them. Discarding a change goes back to the staged version of the file when there is one. In a new folder, it leaves files that Git ignores, such as checkpoints, and repositories of their own. The commit box commits what is staged, or every change when nothing is staged, and can amend the last commit. TrainLoss never commits by itself.

The history lists the branch's commits and marks the last one the remote branch has. A commit that is not pushed yet can be reworded or undone, which returns its changes staged, and several can be folded into one. The branch name in the bar switches or creates branches, and the buttons beside it fetch, pull and push.

When a pull meets uncommitted changes, TrainLoss asks whether to put them aside and bring them back after the pull, commit them first, or add them to the last commit. Uncommitted changes when pulling, under Git in Settings, makes one of these the default. A merge that stops on conflicts lists the conflicted files, and Finish or Abort completes it.
