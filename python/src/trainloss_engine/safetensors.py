"""Reads tensors from safetensors files without torch.

Local files are memory-mapped, so reading one tensor touches only its bytes. Files on
the Hugging Face Hub are read with HTTP range requests.
"""

from __future__ import annotations

import json
import os
import struct
import threading
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .rpc import INVALID_PARAMS, EngineError

MAX_HEADER_BYTES = 100 * 1024 * 1024
HUB = "https://huggingface.co"
# Tensors downloaded from the Hub stay in memory up to this size, so that the statistics,
# unit norms and matrix view of one tensor share a single download.
HUB_CACHE_BYTES = 128 * 1024 * 1024

# BF16 has no NumPy type; it is read as uint16 and widened to float32.
DTYPES: dict[str, str] = {
    "F64": "<f8",
    "F32": "<f4",
    "F16": "<f2",
    "BF16": "<u2",
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "i1",
    "U8": "u1",
    "BOOL": "?",
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def count(self) -> int:
        result = 1
        for size in self.shape:
            result *= size
        return result


@dataclass(frozen=True)
class Header:
    tensors: dict[str, TensorInfo]
    data_start: int


def parse_header(raw: bytes) -> Header:
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError as error:
        raise EngineError("The safetensors header is not valid JSON") from error
    tensors: dict[str, TensorInfo] = {}
    for name, entry in entries.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        tensors[name] = TensorInfo(name, entry["dtype"], tuple(entry["shape"]), start, end)
    return Header(tensors, 8 + len(raw))


def _header_length(prefix: bytes) -> int:
    if len(prefix) < 8:
        raise EngineError("Not a safetensors file")
    (length,) = struct.unpack("<Q", prefix[:8])
    if length == 0 or length > MAX_HEADER_BYTES:
        raise EngineError("Not a safetensors file")
    return int(length)


def to_float32(values: NDArray[Any], dtype: str) -> NDArray[Any]:
    """Widens stored values to float32 for statistics."""
    if dtype == "BF16":
        return (values.astype(np.uint32) << 16).view(np.float32)
    if dtype not in DTYPES:
        raise EngineError(f"Tensors of type {dtype} are not supported")
    return values.astype(np.float32, copy=False)


class Source:
    """A model folder on disk or a repository on the Hub."""

    def header(self, file: str) -> Header:
        raise NotImplementedError

    def read(self, file: str, info: TensorInfo) -> NDArray[Any]:
        """Returns the tensor's stored values with its shape, before widening."""
        raise NotImplementedError

    def read_rows(self, file: str, info: TensorInfo, rows: list[int]) -> NDArray[Any]:
        """Returns selected rows of a 2D tensor, before widening."""
        return np.asarray(self.read(file, info)[rows])


class LocalSource(Source):
    def __init__(self, folder: str) -> None:
        self.folder = Path(folder)
        self._headers: dict[str, Header] = {}
        self._lock = threading.Lock()

    def _path(self, file: str) -> Path:
        # The name is checked, not where it leads: a Hugging Face cache links each file of
        # a snapshot to a blob stored elsewhere.
        name = Path(file)
        if name.name != file or name.suffix != ".safetensors":
            raise EngineError("Weight files must be safetensors files in the model folder")
        return self.folder / name

    def header(self, file: str) -> Header:
        with self._lock:
            if file not in self._headers:
                path = self._path(file)
                with path.open("rb") as handle:
                    length = _header_length(handle.read(8))
                    self._headers[file] = parse_header(handle.read(length))
            return self._headers[file]

    def read(self, file: str, info: TensorInfo) -> NDArray[Any]:
        header = self.header(file)
        if info.count == 0:
            return np.zeros(info.shape, dtype=DTYPES[info.dtype])
        return np.memmap(
            self._path(file),
            dtype=DTYPES[info.dtype],
            mode="r",
            offset=header.data_start + info.start,
            shape=info.shape,
        )


class HubSource(Source):
    def __init__(self, repo: str, revision: str) -> None:
        self.repo = repo
        self.revision = revision
        self._headers: dict[str, Header] = {}
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self._cached_bytes = 0

    def _get(self, file: str, start: int, end: int) -> bytes:
        url = f"{HUB}/{self.repo}/resolve/{self.revision}/{file}"
        headers = {"Range": f"bytes={start}-{end}", "User-Agent": "trainloss-engine"}
        token = os.environ.get("HF_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            data: bytes = response.read()
        expected = end - start + 1
        # A server that ignores Range sends the whole file.
        return data[start : end + 1] if len(data) > expected else data

    def header(self, file: str) -> Header:
        with self._lock:
            if file not in self._headers:
                length = _header_length(self._get(file, 0, 7))
                self._headers[file] = parse_header(self._get(file, 8, 8 + length - 1))
            return self._headers[file]

    def read(self, file: str, info: TensorInfo) -> NDArray[Any]:
        header = self.header(file)
        if info.count == 0:
            return np.zeros(info.shape, dtype=DTYPES[info.dtype])
        key = (file, info.name)
        with self._lock:
            raw = self._cache.get(key)
            if raw is not None:
                self._cache.move_to_end(key)
        if raw is None:
            start = header.data_start + info.start
            raw = self._get(file, start, header.data_start + info.end - 1)
            with self._lock:
                if key not in self._cache and len(raw) <= HUB_CACHE_BYTES:
                    self._cache[key] = raw
                    self._cached_bytes += len(raw)
                while self._cached_bytes > HUB_CACHE_BYTES and self._cache:
                    _, dropped = self._cache.popitem(last=False)
                    self._cached_bytes -= len(dropped)
        return np.frombuffer(raw, dtype=DTYPES[info.dtype]).reshape(info.shape)

    def read_rows(self, file: str, info: TensorInfo, rows: list[int]) -> NDArray[Any]:
        """Fetches each row with its own range request instead of the whole tensor."""
        header = self.header(file)
        dtype = np.dtype(DTYPES[info.dtype])
        width = info.count // info.shape[0]
        row_bytes = width * dtype.itemsize
        base = header.data_start + info.start

        def fetch(row: int) -> bytes:
            start = base + row * row_bytes
            return self._get(file, start, start + row_bytes - 1)

        with ThreadPoolExecutor(max_workers=8) as pool:
            chunks = list(pool.map(fetch, rows))
        return np.frombuffer(b"".join(chunks), dtype=dtype).reshape(len(rows), width)


_sources: dict[tuple[str, ...], Source] = {}
_sources_lock = threading.Lock()


def open_source(source: dict[str, Any]) -> Source:
    kind = source.get("kind")
    with _sources_lock:
        if kind == "local" and isinstance(source.get("path"), str):
            key: tuple[str, ...] = ("local", source["path"])
            if key not in _sources:
                _sources[key] = LocalSource(source["path"])
            return _sources[key]
        if kind == "hub" and isinstance(source.get("repo"), str):
            revision = str(source.get("revision") or "main")
            key = ("hub", source["repo"], revision)
            if key not in _sources:
                _sources[key] = HubSource(source["repo"], revision)
            return _sources[key]
    raise EngineError("Unknown model source", INVALID_PARAMS)


def tensor_info(source: Source, file: str, name: str) -> TensorInfo:
    info = source.header(file).tensors.get(name)
    if info is None:
        raise EngineError(f"No tensor named {name} in {file}", INVALID_PARAMS)
    return info
