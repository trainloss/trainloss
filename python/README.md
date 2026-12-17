# trainloss-engine

The Python process behind the TrainLoss desktop app. The app starts it with the Python
interpreter chosen in Settings and talks to it with JSON-RPC 2.0 over standard input and
output, one message per line. At startup the engine moves the protocol to duplicates of
those handles and points the originals at the null device and standard error, so output
from native code cannot reach the protocol stream.

The engine starts on a bare Python 3.10 or newer. Each feature imports its packages when
it is first used and reports the missing packages otherwise:

| Feature                  | Packages                                       |
| ------------------------ | ---------------------------------------------- |
| Weight views             | `numpy`                                        |
| Tokenizer traces         | `tokenizers`                                   |
| Inference traces         | `numpy`, `torch`, `transformers` 4.56 or newer |
| Dataset profiles         | None                                           |
| Parquet datasets         | `pyarrow`                                      |
| Token counts in profiles | `tokenizers`                                   |
| Notebook kernels         | `jupyter_client`, `ipykernel`                  |

`tokenizers` 1.0 removed offsets, normalization and pre-tokenization from its Python API.
With 1.0 installed, tokenizer traces list token IDs and pieces only; versions 0.15 to
0.23 give the full trace.

Dataset profiles read JSON Lines, JSON and Parquet files, compressed with gzip or not,
and plain text files. Each record, row or text file counts as one document.

Inference traces run the model on the GPU when PyTorch finds one. A model saved in
bfloat16 runs in bfloat16, and one saved in float16 runs in float16 on a GPU; everything
else runs in float32. The model stays loaded until another model is traced, its tab is
closed, or the engine stops.

## Development

Tests for inference traces are skipped unless the `inference` extra is installed.

```sh
python -m venv .venv
.venv/bin/pip install -e ".[dev]"   # .venv\Scripts\pip on Windows
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy
```

Run the engine by hand and send it a request:

```sh
echo '{"jsonrpc":"2.0","id":1,"method":"system.info"}' | python -m trainloss_engine
```
