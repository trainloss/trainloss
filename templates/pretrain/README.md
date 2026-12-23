# Pretrain a Llama-style model

This project trains a decoder-only transformer from random weights. The default configuration has 134,515,008 parameters in the shape of SmolLM2-135M: 30 layers, a hidden size of 576, 9 query heads and 3 key-value heads.

| File         | Contents                                                                  |
| ------------ | ------------------------------------------------------------------------- |
| `prepare.py` | Tokenizes text into `data/train.bin` and `data/val.bin`.                  |
| `model.py`   | The model, with checkpoint saving and loading in the Hugging Face format. |
| `train.py`   | The training loop.                                                        |

## Setup

The scripts need Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
```

On a computer with an NVIDIA GPU, install the CUDA build of PyTorch first, with the command for your system from pytorch.org.

## Prepare data

```sh
python prepare.py corpus/ --tokenizer HuggingFaceTB/SmolLM2-135M
```

`prepare.py` reads `.txt` files as one document each, and `.jsonl` and `.parquet` files as one document per row, from the `text` field. Each document ends with the tokenizer's end-of-sequence token. About 0.5% of documents go to the validation split. Any tokenizer from the Hugging Face Hub or a local folder works if it has an end-of-sequence token.

A dataset downloaded on TrainLoss's Search page is a folder in `data/` that `prepare.py` reads as it is, such as `python prepare.py data/TinyStories`. When the text is in another column, name it with `--field`.

## Train

```sh
python train.py --name smol
```

Each optimizer step uses `micro_batch_size × block_size × grad_accum_steps` tokens, 65,536 with the defaults. On a CUDA GPU with bfloat16 support, the forward pass runs under bfloat16 autocast. Elsewhere it runs in float32.

Every field of `TrainConfig` in `train.py` and `ModelConfig` in `model.py` can be set on the command line, for example `--num_hidden_layers 24 --micro_batch_size 4`. When the GPU runs out of memory, lower `--micro_batch_size` and raise `--grad_accum_steps` by the same factor. The tokens per step stay the same.

Training writes two folders:

- `runs/<name>/metrics.jsonl` gets the training loss, learning rate, gradient norm and throughput every `log_interval` steps, and the validation loss every `eval_interval` steps. TrainLoss's Runs view charts the file while training runs.
- `out/<name>/` holds the latest checkpoint, saved every `save_interval` steps: `config.json`, `model.safetensors` in bfloat16, the tokenizer files and `training_state.pt` with the optimizer and sampler state.

To continue an interrupted run, repeat the command with `--resume`. The model settings then come from the checkpoint.

## Use the checkpoint

TrainLoss's Models view lists `out/<name>` with the other models in the project. The checkpoint also loads with `transformers`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("out/smol")
tokenizer = AutoTokenizer.from_pretrained("out/smol")
```
