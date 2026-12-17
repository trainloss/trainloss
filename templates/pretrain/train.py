"""Pretrains the model in model.py on the token files from prepare.py.

    python train.py --name smol --max_steps 20000

Every field of TrainConfig and ModelConfig can be set with --field value. Metrics go to
runs/<name>/metrics.jsonl and checkpoints to out/<name>/. Run the same command with
--resume to continue from the last checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from model import CausalLM, ModelConfig


@dataclass
class TrainConfig:
    name: str = "run"
    data: str = "data"
    seed: int = 0
    # Batch: tokens per optimizer step = micro_batch_size * block_size * grad_accum_steps.
    block_size: int = 1024
    micro_batch_size: int = 8
    grad_accum_steps: int = 8
    max_steps: int = 20000
    # AdamW with linear warmup and cosine decay to min_lr.
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 700
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    # Logging, evaluation and checkpoints, in optimizer steps.
    log_interval: int = 10
    eval_interval: int = 500
    eval_batches: int = 50
    save_interval: int = 1000
    resume: bool = False
    compile: bool = False


def parse_args() -> tuple[TrainConfig, dict[str, object]]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for cls in (TrainConfig, ModelConfig):
        for field in fields(cls):
            default = field.default
            if isinstance(default, bool):
                parser.add_argument(f"--{field.name}", action=argparse.BooleanOptionalAction)
            elif default is None:
                parser.add_argument(f"--{field.name}", type=int)
            else:
                parser.add_argument(f"--{field.name}", type=type(default))
    given = {key: value for key, value in vars(parser.parse_args()).items() if value is not None}
    train_names = {field.name for field in fields(TrainConfig)}
    train = TrainConfig(**{k: v for k, v in given.items() if k in train_names})
    model = {k: v for k, v in given.items() if k not in train_names}
    return train, model


def learning_rate(step: int, config: TrainConfig) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return config.min_lr + cosine * (config.learning_rate - config.min_lr)


class TokenFile:
    """Samples random windows of a flat token file."""

    def __init__(self, path: Path, dtype: str, block_size: int, device: torch.device) -> None:
        self.tokens = np.memmap(path, dtype=dtype, mode="r")
        if len(self.tokens) <= block_size:
            raise SystemExit(f"{path} has {len(self.tokens)} tokens; block_size needs more")
        self.block_size = block_size
        self.device = device

    def batch(self, size: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.randint(len(self.tokens) - self.block_size, (size,), generator=generator)
        rows = [self.tokens[i : i + self.block_size + 1].astype(np.int64) for i in starts]
        window = torch.from_numpy(np.stack(rows))
        if self.device.type == "cuda":
            window = window.pin_memory().to(self.device, non_blocking=True)
        else:
            window = window.to(self.device)
        return window[:, :-1], window[:, 1:]


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def optimizer_for(model: CausalLM, config: TrainConfig, device: torch.device) -> torch.optim.AdamW:
    # Matrices and embeddings decay; norm weights do not.
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    other = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": other, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        fused=device.type == "cuda",
    )


class Metrics:
    """Appends one JSON object per line, the format TrainLoss's Runs view reads."""

    def __init__(self, path: Path, resume: bool) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a" if resume else "w", encoding="utf-8")

    def log(self, **values: float | int) -> None:
        self.file.write(json.dumps(values) + "\n")
        self.file.flush()


@torch.no_grad()
def evaluate(model: torch.nn.Module, data: TokenFile, config: TrainConfig, autocast) -> float:
    model.eval()
    generator = torch.Generator().manual_seed(config.seed + 1)
    total = 0.0
    for _ in range(config.eval_batches):
        inputs, targets = data.batch(config.micro_batch_size, generator)
        with autocast:
            _, loss = model(inputs, targets)
        total += loss.item()
    model.train()
    return total / config.eval_batches


def main() -> None:
    config, model_overrides = parse_args()
    data = Path(config.data)
    meta = json.loads((data / "meta.json").read_text("utf-8"))
    out = Path("out") / config.name
    state_path = out / "training_state.pt"

    torch.manual_seed(config.seed)
    device = pick_device()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16)

    if config.resume:
        model = CausalLM.load(out, device)
    else:
        model_config = ModelConfig(
            vocab_size=meta["vocab_size"],
            bos_token_id=meta["bos_token_id"],
            eos_token_id=meta["eos_token_id"],
            **model_overrides,
        )
        model = CausalLM(model_config).to(device)
    if config.block_size > model.config.max_position_embeddings:
        raise SystemExit("block_size is larger than max_position_embeddings")
    optimizer = optimizer_for(model, config, device)
    step = 0
    generator = torch.Generator().manual_seed(config.seed)
    if config.resume:
        state = torch.load(state_path, map_location=device, weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]
        generator.set_state(state["generator"])
    print(f"{model.parameter_count():,} parameters on {device}", flush=True)

    train_data = TokenFile(data / "train.bin", meta["dtype"], config.block_size, device)
    val_data = TokenFile(data / "val.bin", meta["dtype"], config.block_size, device)
    metrics = Metrics(Path("runs") / config.name / "metrics.jsonl", config.resume)
    forward = torch.compile(model) if config.compile else model
    tokens_per_step = config.micro_batch_size * config.block_size * config.grad_accum_steps

    def save() -> None:
        model.save(out, torch.bfloat16)
        tokenizer = data / "tokenizer"
        if tokenizer.is_dir():
            for file in tokenizer.iterdir():
                shutil.copy2(file, out / file.name)
        state = {
            "optimizer": optimizer.state_dict(),
            "step": step,
            "generator": generator.get_state(),
            "train_config": asdict(config),
        }
        torch.save(state, state_path)

    model.train()
    started = time.perf_counter()
    window_tokens = 0
    while step < config.max_steps:
        lr = learning_rate(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss_sum = torch.zeros((), device=device)
        for _ in range(config.grad_accum_steps):
            inputs, targets = train_data.batch(config.micro_batch_size, generator)
            with autocast:
                _, loss = forward(inputs, targets)
            (loss / config.grad_accum_steps).backward()
            loss_sum += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        window_tokens += tokens_per_step

        if step % config.log_interval == 0 or step == config.max_steps:
            loss_value = (loss_sum / config.grad_accum_steps).item()
            speed = window_tokens / (time.perf_counter() - started)
            metrics.log(
                step=step,
                loss=loss_value,
                lr=lr,
                grad_norm=grad_norm.item(),
                tokens=step * tokens_per_step,
                tokens_per_second=speed,
            )
            print(
                f"step {step}  loss {loss_value:.4f}  lr {lr:.2e}  {speed:,.0f} tok/s", flush=True
            )
            started = time.perf_counter()
            window_tokens = 0
        paused = False
        if step % config.eval_interval == 0 or step == config.max_steps:
            eval_loss = evaluate(forward, val_data, config, autocast)
            metrics.log(step=step, **{"eval/loss": eval_loss})
            print(f"step {step}  eval loss {eval_loss:.4f}", flush=True)
            paused = True
        if step % config.save_interval == 0 or step == config.max_steps:
            save()
            paused = True
        if paused:
            # Throughput covers training only.
            started = time.perf_counter()
            window_tokens = 0


if __name__ == "__main__":
    main()
