"""Tokenizes text into flat token files for train.py.

    python prepare.py corpus/ --tokenizer HuggingFaceTB/SmolLM2-135M

Reads .txt files (one document per file), .jsonl files and .parquet files (one document
per row, from the "text" field). Each document ends with the tokenizer's end-of-sequence
token. Writes data/train.bin, data/val.bin, data/meta.json and the tokenizer files.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

SUFFIXES = {".txt", ".jsonl", ".parquet"}
BATCH = 1000


def input_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*") if p.suffix in SUFFIXES))
        elif path.suffix in SUFFIXES:
            files.append(path)
        else:
            raise SystemExit(f"Unsupported file type: {path}")
    if not files:
        raise SystemExit("No .txt, .jsonl or .parquet files found")
    return files


def documents(path: Path, field: str) -> Iterator[str]:
    if path.suffix == ".txt":
        yield path.read_text(encoding="utf-8")
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                if line.strip():
                    yield json.loads(line)[field]
    else:
        import pyarrow.parquet as pq

        table = pq.ParquetFile(path)
        for batch in table.iter_batches(columns=[field], batch_size=BATCH):
            yield from batch.column(0).to_pylist()


def batches(files: list[Path], field: str) -> Iterator[list[str]]:
    batch: list[str] = []
    for path in files:
        for text in documents(path, field):
            if text:
                batch.append(text)
            if len(batch) == BATCH:
                yield batch
                batch = []
    if batch:
        yield batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="Files or folders of text")
    parser.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--field", default="text", help="Text field in .jsonl and .parquet")
    parser.add_argument("--val-fraction", type=float, default=0.005)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.eos_token_id is None:
        raise SystemExit("The tokenizer has no end-of-sequence token")
    vocab_size = len(tokenizer)
    dtype = np.uint16 if vocab_size <= 2**16 else np.uint32

    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(args.out / "tokenizer")
    rng = random.Random(args.seed)
    counts = {"train": 0, "val": 0}
    last: np.ndarray | None = None
    with (args.out / "train.bin").open("wb") as train, (args.out / "val.bin").open("wb") as val:
        for texts in batches(input_files(args.inputs), args.field):
            # verbose=False: documents longer than the model's context are expected here.
            encoded = tokenizer(texts, add_special_tokens=False, verbose=False)
            for ids in encoded["input_ids"]:
                tokens = np.array([*ids, tokenizer.eos_token_id], dtype=dtype)
                split = "val" if rng.random() < args.val_fraction else "train"
                tokens.tofile(val if split == "val" else train)
                counts[split] += len(tokens)
                last = tokens
        if counts["val"] == 0 and last is not None:
            # Small inputs can leave validation empty; it then repeats the last document.
            last.tofile(val)
            counts["val"] = len(last)

    meta = {
        "tokenizer": args.tokenizer,
        "vocab_size": vocab_size,
        "dtype": np.dtype(dtype).name,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "train_tokens": counts["train"],
        "val_tokens": counts["val"],
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{counts['train']:,} training tokens and {counts['val']:,} validation tokens")


if __name__ == "__main__":
    main()
