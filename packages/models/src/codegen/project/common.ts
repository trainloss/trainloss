/** Python modules every generated project holds, whatever the model. */

/** runs.py: the device, a folder for each training run, and its metrics log. */
export const RUNS_MODULE = `"""What each run uses: the device to run on, a folder of its own, and a metrics log."""

import io
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

import torch

from .config import TrainConfig


def use_utf8_output() -> None:
    """Lets print() write any character, even to a pipe or a file on Windows."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")


def pick_device(name: str = "auto") -> torch.device:
    """The device called \`name\`; "auto" picks a GPU when there is one."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def start_run(config: TrainConfig) -> Path:
    """A new folder in config.out_dir, named by the time, holding the run's settings."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run = Path(config.out_dir) / stamp
    count = 1
    while run.exists():
        count += 1
        run = Path(config.out_dir) / f"{stamp}-{count}"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    return run


def write_metrics(log: TextIO, values: dict[str, float]) -> None:
    """Adds a line to metrics.jsonl. TrainLoss charts each value against its step.

    A value that is not a finite number is written as null, since JSON has no NaN.
    """
    finite = {key: value if math.isfinite(value) else None for key, value in values.items()}
    log.write(json.dumps(finite) + "\\n")
    log.flush()
`;

/** weights.py: safetensors files under the state-dict keys TrainLoss uses. */
export const WEIGHTS_MODULE = `"""Saving and loading weights as safetensors, under the state-dict keys TrainLoss uses."""

from pathlib import Path

from safetensors.torch import load_model, save_model
from torch import nn


def load_weights(model: nn.Module, path: str | Path) -> list[str]:
    """Loads \`path\` into \`model\` and returns the tensors it holds no values for.

    Those keep their fresh values, as layers added in TrainLoss do.
    """
    missing, unexpected = load_model(model, str(path), strict=False)
    if unexpected:
        names = ", ".join(sorted(unexpected))
        raise ValueError(f"{path} holds tensors the model does not have: {names}")
    return sorted(missing)


def save_weights(model: nn.Module, path: str | Path) -> None:
    """Writes every tensor of \`model\` to \`path\`."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_model(model, str(path))
`;

/**
 * parse_args() for train.py: every TrainConfig field as an option, and, for networks
 * that start from a weights file, --weights.
 */
export function parseArgsCode(weights: boolean): string {
  const signature = weights
    ? 'def parse_args(argv: list[str] | None = None) -> tuple[TrainConfig, str | None]:'
    : 'def parse_args(argv: list[str] | None = None) -> TrainConfig:';
  const end = weights
    ? `    parser.add_argument("--weights", default=WEIGHTS, help="the .safetensors file to start from")
    args = parser.parse_args(argv)
    config = TrainConfig(**{field.name: getattr(args, field.name) for field in fields(TrainConfig)})
    return config, args.weights`
    : `    args = parser.parse_args(argv)
    return TrainConfig(**{field.name: getattr(args, field.name) for field in fields(TrainConfig)})`;
  return `${signature}
    """TrainConfig's defaults, changed by any options given on the command line."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    for field in fields(TrainConfig):
        default = getattr(defaults, field.name)
        flag = "--" + field.name.replace("_", "-")
        parser.add_argument(flag, type=type(default), default=default)
${end}`;
}
