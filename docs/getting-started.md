# Getting started

This page covers the first steps in TrainLoss: opening a project, setting up Python and looking inside a model.

## Open a project

A project is a folder on your computer. Open folder, in the Explorer, opens an existing folder. New project creates a folder from a template:

- **Pretrain a Llama-style model** trains a decoder-only transformer from random weights.
- **Fine-tune a model with the Trainer** continues training a model from the Hugging Face Hub on your text.

The Explorer lists the project's files. Notebooks open in the notebook editor, PDFs in the PDF viewer, and other files in the code editor. Run Python file, in the editor tab bar, runs the open file in the terminal.

The PDF viewer shows page thumbnails down the side and draws pages as they scroll into view. Zoom with the buttons or Ctrl and the mouse wheel, fit the page width or the whole page, rotate the pages, or show the file in its folder. It reloads when the file changes on disk.

## Set up Python

Notebooks and the views of Hugging Face models run in a Python engine that TrainLoss starts when a feature needs it. The landmark networks run inside TrainLoss without it. The engine needs Python 3.10 or later. TrainLoss uses the first of these interpreters that it finds:

1. The interpreter path set under Python in Settings.
2. A virtual environment in the project, in a folder named `.venv`, `venv` or `env`.
3. `py -3` or `python` on Windows, and `python3` or `python` on macOS and Linux.

On macOS and Linux, when TrainLoss is not started from a terminal, it reads PATH from your login shell, so it finds the Python that your terminal finds.

When a feature needs a package that the interpreter lacks, such as `torch` or `tokenizers`, TrainLoss offers to install it.

## Look inside a model

The Models view lists landmark models from the 1958 Mark I Perceptron to OLMo 2 1B, model folders in the project and models in the Hugging Face cache. Enter a repository name, such as `HuggingFaceTB/SmolLM2-135M`, to open a model from the Hub.

A model opens in a 3D view with the model panel beside it. The switcher at the top left of the view picks what it shows; the Tokenizer view is for language models.

| View         | Shows                                                                                                                                                                                                                                                                 |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Architecture | The layers in 3D. Selecting a layer or a part shows its shapes, kernel, parameters and connections in the model panel.                                                                                                                                                |
| Weights      | The trained values in 3D. For the landmark networks: each convolution's filters drawn on its maps, and each unit colored by the size of its incoming weights. For transformers: the weight norm of every head and MLP unit, and each tensor's histogram and heat map. |
| Tokenizer    | How text splits into tokens, stage by stage, with each token's ID, bytes and embedding row.                                                                                                                                                                           |
| Pass         | An input sent through the model one step at a time, over the 3D view: the input and the run and playback controls along the top, the steps down the left, and what the current step does written in the view above that part of the model.                            |

The model panel holds the parameter count by component, the architecture, export, the checkpoint and the papers behind landmark models. The agent opens as a second tab in the same panel, so the 3D view keeps its size.

### Follow a pass

Each landmark network starts from an input like the one its authors used: a handwritten digit for LeNet, a printed letter for the Mark I Perceptron, a word for NETtalk, simple pictures for AlexNet, VGG-16 and ResNet-50, and a sentence with its translation for the sequence-to-sequence model and the 2017 Transformer. Draw your own digit or letter, paint a picture, open an image file or type your own text, and save an input under a name to use it again. For a language model, the text you type appears as tokens where the model reads them, before it runs; Run, or Enter, sends it through.

The 3D view follows the pass: the step it is at lights up, the layers it has not reached wait in the dark, and the camera moves along with it. Each step of a layered network draws its output on its layer, maps on the panels and values on the units. In a transformer, the heads are colored by how widely they spread their attention, and a note after each layer it has passed shows the token the model would predict from there. The crosshair button stops the camera from following.

Above the part of the model the pass is at, the view writes what the step does and what the input looks like there, and the note moves along with the pass. For a transformer, each token shows its vector at that point, how far the layer moved it and the token the model would predict from there; for a layered network, the note shows the step's maps or units.

A pass waits at its first step. The arrows, or the Left and Right keys, move between steps; Space plays and pauses, and the loop button keeps the pass playing until you stop it. Click a number in the note to see how it is calculated: the calculation opens under it, one step to a line, with the numbers put in. For a transformer token, that is its embedding, the shares attention takes of each token, what attention and the MLP add to the stream, and how the scores become probabilities. For a convolution, it is the filter's window, the largest products, the sum, the bias and the activation; click another place on a map to pick it. Dense layers show a unit's weighted sum, pooling layers the window they reduce, normalization layers their mean and variance, and recurrent layers their gates. A token or unit you pick stays picked as you step.

LeNet-5 and the 1989 LeNet run with weights trained by TrainLoss on MNIST, and the Mark I Perceptron with weights trained ahead of time by the perceptron rule; all three ship with the app. The other landmark networks run with fixed untrained weights, seeded so that every pass gives the same numbers. Hugging Face models run with their checkpoint in the Python engine.

### Edit and export

The architecture in the model panel is editable. The 3D view keeps its camera as you change it, and added layers, heads and units grow in. For a transformer, change the layers, heads, widths and other settings; for a layered network, select a layer to change its settings, skip it, switch off some of its units, add a layer after it or remove it. Changes apply to a copy of the model, which starts from the trained weights. In a transformer, tensors that keep their shape are copied, and added layers, heads and feed-forward units copy trained ones with the weights that write into the stream at zero, so the model still predicts what the checkpoint does; removed ones are dropped, and a changed width keeps what fits and predicts differently. In a layered network with trained weights, a resized layer keeps its weights the same way, and an added layer starts untrained. Skipping a layer passes its input straight through, and switching off units or heads sets their outputs to zero. Reset returns to the published design.

Export, in the model panel, writes the model as it stands: PyTorch code for a layered network, or Hugging Face Transformers code for a transformer, with every change. Copy code puts it on the clipboard, and Create notebook saves a notebook in `notebooks/` in the project, with the weights and input the app ran with, so it reproduces the pass. An edited transformer's notebook starts from the checkpoint's weights with the same code the app uses.

### Models in your own code

When a notebook or Python file defines a PyTorch model, a bar above the code names it. Select the name to open the model in the same view, under the layer names from your code. TrainLoss reads the layers from `__init__` and their order from `forward`, and the input shape from a `torch.randn` call, a dataset such as MNIST or CIFAR-10, or the first layer's sizes. It also recognizes torchvision models such as `resnet50()` and Hugging Face models loaded with `from_pretrained`. Layers it cannot read, such as attention modules, `Conv1d` and layers built in loops, are listed with a note.

Other models open in the Architecture view only:

- **Any other model with safetensors weights**, such as a ResNet or a vision transformer from the Hub, is drawn from its tensor names and shapes. Each repeated block becomes a column, and modules appear in the order their names suggest.

## Track training runs

The Runs view lists training logs in the project: `metrics.jsonl` files, `metrics.csv` files from Lightning and output folders of the Hugging Face Trainer. Opening a run charts every metric it logs, and the charts follow the files while training writes to them.

A `metrics.jsonl` file holds one JSON object per line. Numeric fields become charts, and the `step` field, when present, sets the x axis:

```json
{"step": 100, "loss": 3.42, "lr": 0.0006}
{"step": 100, "eval/loss": 3.51}
```

## Use the agent

The agent panel opens from the activity bar. While a model is open, the agent opens as a tab in the model panel. It needs a provider and an API key, which you add under Agent in Settings. The agent reads files in the project, edits them, runs commands, and summarizes models and training runs. Every file change and command waits for your approval.
