"""Continues training a causal language model on your text with the Hugging Face Trainer.

    python train.py corpus/ --model HuggingFaceTB/SmolLM2-135M --name smol-notes

Reads .txt files (one document per file), .jsonl files and .parquet files (one document
per row, from the "text" field). The Trainer writes checkpoints and its log to
out/<name>/, which TrainLoss's Runs view reads, and the final model to out/<name>/final/.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterator
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

SUFFIXES = {".txt", ".jsonl", ".parquet"}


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

        yield from pq.read_table(path, columns=[field]).column(0).to_pylist()


class Blocks(torch.utils.data.Dataset):
    """Fixed-length blocks cut from documents joined by the end-of-sequence token."""

    def __init__(self, ids: list[int], block_size: int) -> None:
        count = len(ids) // block_size
        self.blocks = torch.tensor(ids[: count * block_size]).view(count, block_size)

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        block = self.blocks[index]
        # The model shifts labels by one position itself.
        return {"input_ids": block, "labels": block.clone()}


def token_ids(texts: list[str], tokenizer) -> list[int]:
    ids: list[int] = []
    for start in range(0, len(texts), 1000):
        # verbose=False: documents longer than the model's context are expected here.
        encoded = tokenizer(texts[start : start + 1000], add_special_tokens=False, verbose=False)
        for row in encoded["input_ids"]:
            ids.extend(row)
            ids.append(tokenizer.eos_token_id)
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="Files or folders of text")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--name", default="finetune")
    parser.add_argument("--field", default="text", help="Text field in .jsonl and .parquet")
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1, help="Overrides --epochs when set")
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--val_fraction", type=float, default=0.02)
    parser.add_argument("--log_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.eos_token_id is None:
        raise SystemExit("The tokenizer has no end-of-sequence token")
    texts = [
        text for path in input_files(args.inputs) for text in documents(path, args.field) if text
    ]
    random.Random(args.seed).shuffle(texts)
    held_out = max(1, int(len(texts) * args.val_fraction)) if len(texts) > 1 else 0
    train = Blocks(token_ids(texts[held_out:], tokenizer), args.block_size)
    val = Blocks(token_ids(texts[:held_out], tokenizer), args.block_size) if held_out else None
    if len(train) == 0:
        raise SystemExit("Not enough text for one block; lower --block_size")
    if val is not None and len(val) == 0:
        val = None
    print(f"{len(train)} training blocks, {len(val) if val else 0} validation blocks")

    model = AutoModelForCausalLM.from_pretrained(args.model)
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    out = Path("out") / args.name
    training = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=0.1,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=args.log_steps,
        eval_strategy="steps" if val is not None else "no",
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=bf16,
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=train,
        eval_dataset=val,
        data_collator=default_data_collator,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_state()
    trainer.save_model(str(out / "final"))


if __name__ == "__main__":
    main()
