"""Statistics and downsampled views of weight tensors.

Large tensors are processed in chunks so memory use stays near the chunk size no matter
how big the model is.
"""

from __future__ import annotations

import base64
import math
from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .rpc import INVALID_PARAMS, EngineError, method
from .safetensors import Source, TensorInfo, open_source, tensor_info, to_float32

CHUNK_ELEMENTS = 1 << 22


def encode(values: NDArray[Any]) -> str:
    """Float32 values as base64, the format the desktop app decodes."""
    return base64.b64encode(np.ascontiguousarray(values, dtype="<f4").tobytes()).decode("ascii")


def _as_matrix(values: NDArray[Any]) -> NDArray[Any]:
    if values.ndim == 0:
        return values.reshape(1, 1)
    if values.ndim == 1:
        return values.reshape(1, -1)
    return values.reshape(values.shape[0], -1)


def _row_chunks(matrix: NDArray[Any], dtype: str) -> Iterator[tuple[int, NDArray[Any]]]:
    """Yields (first row, float32 rows) with about CHUNK_ELEMENTS values each."""
    rows_per_chunk = max(1, CHUNK_ELEMENTS // max(1, matrix.shape[1]))
    for start in range(0, matrix.shape[0], rows_per_chunk):
        yield start, to_float32(np.asarray(matrix[start : start + rows_per_chunk]), dtype)


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def tensor_stats(values: NDArray[Any], info: TensorInfo, bins: int) -> dict[str, Any]:
    matrix = _as_matrix(values)
    count = info.count
    total = 0.0
    total_squares = 0.0
    low = math.inf
    high = -math.inf
    zeros = 0
    non_finite = 0
    for _, chunk in _row_chunks(matrix, info.dtype):
        finite = np.isfinite(chunk)
        if not finite.all():
            non_finite += int((~finite).sum())
            chunk = chunk[finite]
        if chunk.size == 0:
            continue
        wide = chunk.astype(np.float64)
        total += float(wide.sum())
        total_squares += float(np.square(wide).sum())
        low = min(low, float(chunk.min()))
        high = max(high, float(chunk.max()))
        zeros += int((chunk == 0).sum())

    finite_count = count - non_finite
    histogram: list[int] = [0] * bins
    if finite_count > 0:
        edges = (low, high if high > low else low + 1.0)
        for _, chunk in _row_chunks(matrix, info.dtype):
            chunk = chunk[np.isfinite(chunk)]
            counts, _ = np.histogram(chunk, bins=bins, range=edges)
            histogram = [a + int(b) for a, b in zip(histogram, counts, strict=True)]

    mean = total / finite_count if finite_count else 0.0
    variance = max(0.0, total_squares / finite_count - mean * mean) if finite_count else 0.0
    return {
        "name": info.name,
        "dtype": info.dtype,
        "shape": list(info.shape),
        "count": count,
        "mean": _finite(mean),
        "std": _finite(math.sqrt(variance)),
        "min": _finite(low) if finite_count else None,
        "max": _finite(high) if finite_count else None,
        "absMax": _finite(max(abs(low), abs(high))) if finite_count else None,
        "l2": _finite(math.sqrt(total_squares)),
        "zeroFraction": zeros / count if count else 0.0,
        "nonFinite": non_finite,
        "histogram": {
            "min": _finite(low) if finite_count else 0.0,
            "max": _finite(high) if finite_count else 0.0,
            "counts": histogram,
        },
    }


def _load(source: dict[str, Any], file: str, name: str) -> tuple[Source, TensorInfo, NDArray[Any]]:
    opened = open_source(source)
    info = tensor_info(opened, file, name)
    return opened, info, opened.read(file, info)


@method("weights.stats")
def stats(source: dict[str, Any], tensors: list[dict[str, str]], bins: int = 64) -> dict[str, Any]:
    """Summary statistics and a histogram for each requested tensor."""
    if not 2 <= bins <= 512:
        raise EngineError("bins must be between 2 and 512", INVALID_PARAMS)
    results = []
    for entry in tensors:
        _, info, values = _load(source, entry["file"], entry["name"])
        results.append(tensor_stats(values, info, bins))
    return {"tensors": results}


@method("weights.unitNorms")
def unit_norms(source: dict[str, Any], file: str, name: str, axis: int = 0) -> dict[str, Any]:
    """L2 norm of the weights of each unit along `axis`: rows for axis 0, columns for 1."""
    _, info, values = _load(source, file, name)
    if values.ndim == 1:
        return {
            "count": values.shape[0],
            "data": encode(np.abs(to_float32(np.asarray(values), info.dtype))),
        }
    matrix = _as_matrix(values)
    norms: NDArray[np.float64]
    if axis == 0:
        norms = np.empty(matrix.shape[0], dtype=np.float64)
        for start, chunk in _row_chunks(matrix, info.dtype):
            norms[start : start + chunk.shape[0]] = np.sqrt(
                np.square(chunk, dtype=np.float64).sum(axis=1)
            )
    elif axis == 1:
        squares = np.zeros(matrix.shape[1], dtype=np.float64)
        for _, chunk in _row_chunks(matrix, info.dtype):
            squares += np.square(chunk, dtype=np.float64).sum(axis=0)
        norms = np.sqrt(squares)
    else:
        raise EngineError("axis must be 0 or 1", INVALID_PARAMS)
    return {"count": int(norms.shape[0]), "data": encode(norms)}


def _bin_edges(size: int, bins: int) -> NDArray[np.int64]:
    edges: NDArray[np.int64] = np.linspace(0, size, bins + 1).round().astype(np.int64)
    return edges


@method("weights.matrix")
def matrix(
    source: dict[str, Any], file: str, name: str, rows: int = 96, cols: int = 96
) -> dict[str, Any]:
    """Splits the tensor into a grid of blocks and returns each block's mean and RMS."""
    if not (1 <= rows <= 1024 and 1 <= cols <= 1024):
        raise EngineError("rows and cols must be between 1 and 1024", INVALID_PARAMS)
    _, info, values = _load(source, file, name)
    data = _as_matrix(values)
    out_rows = min(rows, data.shape[0])
    out_cols = min(cols, data.shape[1])
    col_edges = _bin_edges(data.shape[1], out_cols)
    row_of = (np.arange(data.shape[0]) * out_rows) // data.shape[0]
    sums = np.zeros((out_rows, out_cols), dtype=np.float64)
    squares = np.zeros((out_rows, out_cols), dtype=np.float64)
    counts: NDArray[np.float64] = np.zeros((out_rows, out_cols), dtype=np.float64)
    widths = np.diff(col_edges).astype(np.float64)
    for start, chunk in _row_chunks(data, info.dtype):
        wide = chunk.astype(np.float64)
        bins = row_of[start : start + chunk.shape[0]]
        np.add.at(sums, bins, np.add.reduceat(wide, col_edges[:-1], axis=1))
        np.add.at(squares, bins, np.add.reduceat(np.square(wide), col_edges[:-1], axis=1))
        np.add.at(counts, bins, np.broadcast_to(widths, (chunk.shape[0], out_cols)))
    counts = np.maximum(counts, 1)
    means = sums / counts
    rms = np.sqrt(squares / counts)

    def largest(grid: NDArray[np.float64]) -> float:
        finite = grid[np.isfinite(grid)]
        return float(np.abs(finite).max()) if finite.size else 0.0

    return {
        "shape": list(info.shape),
        "rows": out_rows,
        "cols": out_cols,
        "absMax": largest(means),
        "rmsMax": largest(rms),
        "data": encode(means),
        "rms": encode(rms),
    }


MAX_ROWS = 256


@method("weights.rows")
def rows(source: dict[str, Any], file: str, name: str, indices: list[int]) -> dict[str, Any]:
    """Selected rows of a 2D tensor, such as the embedding vectors of some tokens."""
    if not indices or len(indices) > MAX_ROWS:
        raise EngineError(f"Request between 1 and {MAX_ROWS} rows", INVALID_PARAMS)
    opened = open_source(source)
    info = tensor_info(opened, file, name)
    if len(info.shape) != 2:
        raise EngineError(f"{name} is not a matrix", INVALID_PARAMS)
    if any(not 0 <= index < info.shape[0] for index in indices):
        raise EngineError("Row index out of range", INVALID_PARAMS)
    values = to_float32(opened.read_rows(file, info, list(indices)), info.dtype)
    return {"count": len(indices), "width": int(info.shape[1]), "data": encode(values)}
