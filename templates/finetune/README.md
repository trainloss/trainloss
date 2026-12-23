# Fine-tune a model with the Trainer

This project continues training a causal language model on your text with the Hugging Face `Trainer`. The default model is SmolLM2-135M.

## Setup

The script needs Python 3.10 or later.

```sh
python -m pip install -r requirements.txt
```

On a computer with an NVIDIA GPU, install the CUDA build of PyTorch first, with the command for your system from pytorch.org.

## Train

```sh
python train.py corpus/ --model HuggingFaceTB/SmolLM2-135M --name notes
```

`train.py` reads `.txt` files as one document each, and `.jsonl` and `.parquet` files as one document per row, from the `text` field. It joins the documents with the end-of-sequence token and cuts them into blocks of `--block_size` tokens. 2% of documents are held out for validation.

A dataset downloaded on TrainLoss's Search page is a folder in `data/` that `train.py` reads as it is, such as `python train.py data/TinyStories --name stories`. When the text is in another column, name it with `--field`.

The learning rate warms up over `--warmup_steps` steps and then follows a cosine decay. Training runs for `--epochs` passes over the data, or for `--max_steps` steps when that is set. On a CUDA GPU with bfloat16 support, training uses bfloat16 mixed precision. Run `python train.py --help` for every option.

The `Trainer` writes checkpoints and `trainer_state.json` to `out/<name>/`, which TrainLoss's Runs view charts. It keeps the two most recent checkpoints. The final model and tokenizer go to `out/<name>/final/`, which the Models view lists with the other models in the project.
