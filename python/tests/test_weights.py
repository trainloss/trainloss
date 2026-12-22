from __future__ import annotations

import base64
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from trainloss_engine import weights
from trainloss_engine.rpc import EngineError
from trainloss_engine.safetensors import to_float32


def bf16(values: np.ndarray) -> np.ndarray:
    """Rounds float32 values to bfloat16 by keeping the top 16 bits."""
    return (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    header: dict[str, object] = {}
    blobs = []
    offset = 0
    for name, (dtype, array) in tensors.items():
        blob = array.tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def decode(data: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(data), dtype="<f4")


@pytest.fixture
def model(tmp_path: Path) -> dict[str, str]:
    rng = np.random.default_rng(0)
    write_safetensors(
        tmp_path / "model.safetensors",
        {
            "dense.weight": ("F32", rng.normal(size=(6, 8)).astype(np.float32)),
            "half.weight": ("BF16", bf16(np.array([[1.5, -2.0], [0.0, 3.0]], dtype=np.float32))),
            "norm.weight": ("F16", np.array([1.0, 0.5, 2.0], dtype=np.float16)),
        },
    )
    return {"kind": "local", "path": str(tmp_path)}


def test_bf16_widens_exactly() -> None:
    values = np.array([1.5, -2.0, 0.15625], dtype=np.float32)
    assert np.array_equal(to_float32(bf16(values), "BF16"), values)


def test_stats_match_numpy(model: dict[str, str], tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    expected = rng.normal(size=(6, 8)).astype(np.float32)
    [result] = weights.stats(model, [{"file": "model.safetensors", "name": "dense.weight"}])[
        "tensors"
    ]
    assert result["count"] == 48
    assert result["mean"] == pytest.approx(float(expected.mean()), abs=1e-6)
    assert result["std"] == pytest.approx(float(expected.std()), abs=1e-5)
    assert result["min"] == pytest.approx(float(expected.min()))
    assert result["l2"] == pytest.approx(float(np.linalg.norm(expected)), rel=1e-6)
    assert sum(result["histogram"]["counts"]) == 48


def test_stats_read_bfloat16(model: dict[str, str]) -> None:
    [result] = weights.stats(model, [{"file": "model.safetensors", "name": "half.weight"}])[
        "tensors"
    ]
    assert result["max"] == 3.0
    assert result["min"] == -2.0
    assert result["zeroFraction"] == 0.25


def test_unit_norms_by_row_and_column(model: dict[str, str]) -> None:
    rows = weights.unit_norms(model, "model.safetensors", "half.weight", axis=0)
    assert rows["count"] == 2
    assert decode(rows["data"]) == pytest.approx([2.5, 3.0])
    columns = weights.unit_norms(model, "model.safetensors", "half.weight", axis=1)
    assert decode(columns["data"]) == pytest.approx([1.5, np.sqrt(13.0)])
    vector = weights.unit_norms(model, "model.safetensors", "norm.weight")
    assert decode(vector["data"]) == pytest.approx([1.0, 0.5, 2.0])


def test_matrix_averages_blocks(model: dict[str, str]) -> None:
    rng = np.random.default_rng(0)
    expected = rng.normal(size=(6, 8)).astype(np.float32)
    result = weights.matrix(model, "model.safetensors", "dense.weight", rows=3, cols=2)
    grid = decode(result["data"]).reshape(3, 2)
    assert grid[0, 0] == pytest.approx(float(expected[0:2, 0:4].mean()), abs=1e-6)
    assert grid[2, 1] == pytest.approx(float(expected[4:6, 4:8].mean()), abs=1e-6)
    rms = decode(result["rms"]).reshape(3, 2)
    assert rms[1, 0] == pytest.approx(
        float(np.sqrt(np.square(expected[2:4, 0:4]).mean())), abs=1e-6
    )


def test_rejects_files_outside_the_folder(model: dict[str, str]) -> None:
    with pytest.raises(EngineError):
        weights.stats(model, [{"file": "../other.safetensors", "name": "x"}])


def test_reads_files_linked_from_elsewhere(tmp_path: Path) -> None:
    """A Hugging Face cache links each file of a snapshot to a blob stored elsewhere."""
    blobs = tmp_path / "blobs"
    snapshot = tmp_path / "snapshots" / "0123abcd"
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    write_safetensors(blobs / "9f8e7d", {"w": ("F32", np.ones((2, 2), dtype=np.float32))})
    try:
        (snapshot / "model.safetensors").symlink_to(blobs / "9f8e7d")
    except OSError:
        pytest.skip("This system cannot create symbolic links")
    source = {"kind": "local", "path": str(snapshot)}
    norms = weights.unit_norms(source, "model.safetensors", "w")
    assert decode(norms["data"]) == pytest.approx([np.sqrt(2.0), np.sqrt(2.0)])


def test_reports_unknown_tensors(model: dict[str, str]) -> None:
    with pytest.raises(EngineError, match="No tensor named missing"):
        weights.stats(model, [{"file": "model.safetensors", "name": "missing"}])


def test_rows_returns_selected_rows(model: dict[str, str]) -> None:
    rng = np.random.default_rng(0)
    expected = rng.normal(size=(6, 8)).astype(np.float32)
    result = weights.rows(model, "model.safetensors", "dense.weight", [4, 1])
    assert result["width"] == 8
    assert decode(result["data"]).reshape(2, 8) == pytest.approx(expected[[4, 1]])
    with pytest.raises(EngineError, match="out of range"):
        weights.rows(model, "model.safetensors", "dense.weight", [6])
