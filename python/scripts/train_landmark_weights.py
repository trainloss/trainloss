"""Trains the weights TrainLoss ships for LeNet-5 and the 1989 LeNet.

Both models are built from the PyTorch code TrainLoss generates (the fixtures in
tests/fixtures/generated), so the saved state dicts load into the app's pass and into
notebooks the app writes. Digits are prepared the way the app prepares a drawing: an
MNIST digit fills a 20 x 20 box centered in 28 x 28, then LeNet-5 pads it to 32 x 32 and
the 1989 network averages it down to 16 x 16.

Usage: python scripts/train_landmark_weights.py MNIST_DIR OUTPUT_DIR
MNIST_DIR holds the four MNIST .gz files.
"""

from __future__ import annotations

import gzip
import json
import math
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

GENERATED = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "generated"


def read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        data = handle.read()
    dims = data[3]
    shape = [int.from_bytes(data[4 + 4 * i : 8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * dims).reshape(shape)


def load_mnist(folder: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    def images(name: str) -> torch.Tensor:
        return torch.from_numpy(read_idx(folder / name).copy()).float().div(255)[:, None]

    def labels(name: str) -> torch.Tensor:
        return torch.from_numpy(read_idx(folder / name).copy()).long()

    return (
        images("train-images-idx3-ubyte.gz"),
        labels("train-labels-idx1-ubyte.gz"),
        images("t10k-images-idx3-ubyte.gz"),
        labels("t10k-labels-idx1-ubyte.gz"),
    )


def jitter(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Small rotations, scalings and shifts, so hand-drawn digits are read as well."""
    count = batch.shape[0]
    angle = (torch.rand(count, generator=generator) - 0.5) * math.radians(24)
    scale = 1 + (torch.rand(count, generator=generator) - 0.5) * 0.3
    shift = (torch.rand(count, 2, generator=generator) - 0.5) * 0.3
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack(
        [torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1
    )
    grid = F.affine_grid(theta, list(batch.shape), align_corners=False)
    return F.grid_sample(batch, grid, align_corners=False, padding_mode="zeros")


def for_lenet5(batch: torch.Tensor) -> torch.Tensor:
    return F.pad(batch, (2, 2, 2, 2)) * 1.275 - 0.1


def for_lenet1989(batch: torch.Tensor) -> torch.Tensor:
    return F.adaptive_avg_pool2d(batch, 16) * 2 - 1


def build(case: str, class_name: str) -> torch.nn.Module:
    module = types.ModuleType(case)
    source = (GENERATED / f"{case}.py").read_text(encoding="utf-8")
    exec(compile(source, f"{case}.py", "exec"), module.__dict__)
    model: torch.nn.Module = getattr(module, class_name)()
    return model


def loss_of(case: str, out: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if case == "lenet_5":
        # Smaller distance wins, so minus the distance is the score.
        return F.cross_entropy(-out, labels)
    targets = F.one_hot(labels, 10).float() * 2 - 1
    return F.mse_loss(out, targets)


def predict(case: str, out: torch.Tensor) -> torch.Tensor:
    return out.argmin(-1) if case == "lenet_5" else out.argmax(-1)


def train(case: str, class_name: str, prepare, data, epochs: int, output: Path) -> dict:
    train_x, train_y, test_x, test_y = data
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    model = build(case, class_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    steps = epochs * math.ceil(len(train_x) / 128)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, total_steps=steps)
    started = time.time()
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_x), generator=generator)
        for start in range(0, len(train_x), 128):
            index = order[start : start + 128]
            images = prepare(jitter(train_x[index], generator))
            loss = loss_of(case, model(images), train_y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        accuracy = evaluate(case, model, prepare, test_x, test_y)
        print(f"{case} epoch {epoch + 1}: loss {loss.item():.4f}, test {accuracy:.2%}", flush=True)
    accuracy = evaluate(case, model, prepare, test_x, test_y)
    details = {
        "dataset": "MNIST",
        "trainImages": len(train_x),
        "testImages": len(test_x),
        "epochs": epochs,
        "testAccuracy": round(accuracy, 4),
        "seconds": round(time.time() - started),
    }
    state = {key: value.detach().float().contiguous() for key, value in model.state_dict().items()}
    save_file(state, str(output), metadata={"trainloss": json.dumps(details)})
    return details


def evaluate(case: str, model, prepare, images, labels) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(images), 1000):
            out = model(prepare(images[start : start + 1000]))
            correct += (predict(case, out) == labels[start : start + 1000]).sum().item()
    return correct / len(images)


def main() -> None:
    mnist, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    data = load_mnist(mnist)
    results = {
        "lenet-5": train("lenet_5", "LeNet5", for_lenet5, data, 12, output / "lenet-5.safetensors"),
        "lenet-1989": train(
            "lenet_1989", "LeNet1989", for_lenet1989, data, 12, output / "lenet-1989.safetensors"
        ),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
