# trainloss-engine

The Python process behind the TrainLoss desktop app. The app starts it with the Python
interpreter chosen in Settings and talks to it with JSON-RPC 2.0 over standard input and
output, one message per line.

The engine needs only NumPy. Features that need more load their packages when they are
first used and report the missing package otherwise:

| Feature              | Packages                    |
| -------------------- | --------------------------- |
| Tokenizer traces     | `tokenizers`                |
| Inference traces     | `torch`, `transformers`     |
| Notebook kernels     | `jupyter_client`, `ipykernel` |

## Development

```sh
python -m venv .venv
.venv/bin/pip install -e ".[dev,tokenizers]"   # .venv\Scripts\pip on Windows
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy
```

Run the engine by hand and send it a request:

```sh
echo '{"jsonrpc":"2.0","id":1,"method":"system.info"}' | python -m trainloss_engine
```
