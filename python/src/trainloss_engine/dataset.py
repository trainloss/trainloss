"""Measures what a local dataset is made of.

`dataset.profile` reads JSON Lines, JSON, Parquet and plain text files and counts
documents, characters, UTF-8 bytes and, with a tokenizer, tokens. Counts are grouped by
a field such as each document's source, so the result is the dataset's composition.

A JSON Lines or JSON record is one document. A Parquet row is one document. A text file
is one document. Fields can be nested with dots, and a nested field stored as a string
holding a dictionary (as the Pile stores `meta`) is read too.
"""

from __future__ import annotations

import ast
import gzip
import json
import math
import os
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .rpc import INVALID_PARAMS, EngineError, MissingDependency, method

FORMATS = {
    ".jsonl": "jsonl",
    ".jsonl.gz": "jsonl",
    ".json": "json",
    ".json.gz": "json",
    ".parquet": "parquet",
    ".txt": "text",
}
MAX_FILES = 2000
MAX_GROUPS = 40
SAMPLE = 200
DEFAULT_LIMIT = 100_000
TOKEN_BATCH = 256


def file_format(path: Path) -> str | None:
    name = path.name.lower()
    for suffix in sorted(FORMATS, key=len, reverse=True):
        if name.endswith(suffix):
            return FORMATS[suffix]
    return None


def data_files(root: Path) -> list[Path]:
    """The supported files at `root`, or under it if it is a folder, in name order."""
    if root.is_file():
        if file_format(root) is None:
            raise EngineError("Unsupported file type", INVALID_PARAMS)
        return [root]
    if not root.is_dir():
        raise EngineError("The dataset path does not exist", INVALID_PARAMS)
    files: list[Path] = []
    for directory, folders, names in os.walk(root):
        folders[:] = sorted(name for name in folders if not name.startswith("."))
        for name in sorted(names):
            path = Path(directory) / name
            if file_format(path) is not None:
                files.append(path)
                if len(files) > MAX_FILES:
                    raise EngineError(f"More than {MAX_FILES:,} data files", INVALID_PARAMS)
    if not files:
        raise EngineError("No JSON Lines, JSON, Parquet or text files found")
    return files


def _open_text(path: Path) -> Any:
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open(encoding="utf-8", errors="replace")


def records(path: Path) -> Iterator[dict[str, Any]]:
    kind = file_format(path)
    if kind == "jsonl":
        with _open_text(path) as handle:
            for line in handle:
                line = line.strip()
                if line:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        yield value
    elif kind == "json":
        with _open_text(path) as handle:
            value = json.load(handle)
        items = value if isinstance(value, list) else [value]
        yield from (item for item in items if isinstance(item, dict))
    elif kind == "text":
        yield {"text": path.read_text(encoding="utf-8", errors="replace")}
    elif kind == "parquet":
        try:
            import pyarrow.parquet as parquet
        except ModuleNotFoundError as error:
            raise MissingDependency(["pyarrow"], "Reading Parquet files") from error
        with parquet.ParquetFile(path) as table:
            for batch in table.iter_batches(batch_size=1024):
                yield from batch.to_pylist()


def lookup(record: dict[str, Any], name: str) -> Any:
    """Reads a dotted field, looking inside nested dictionaries and dictionary strings."""
    value: Any = record
    for part in name.split("."):
        if isinstance(value, str) and value.startswith("{"):
            value = _parse_dict(value)
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _parse_dict(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return None


def _scalar_fields(
    record: dict[str, Any], prefix: str = "", depth: int = 0
) -> Iterator[tuple[str, Any]]:
    for key, value in record.items():
        if not isinstance(key, str):
            continue
        name = f"{prefix}{key}"
        if isinstance(value, str) and value.startswith("{") and depth < 2:
            parsed = _parse_dict(value)
            if isinstance(parsed, dict):
                yield from _scalar_fields(parsed, f"{name}.", depth + 1)
                continue
        if isinstance(value, dict) and depth < 2:
            yield from _scalar_fields(value, f"{name}.", depth + 1)
        elif isinstance(value, (str, int, float, bool)) and value is not None:
            yield name, value


@dataclass
class FieldStats:
    name: str
    count: int = 0
    text_length: int = 0
    values: Counter[str] = field(default_factory=Counter)


def detect_fields(sample: list[dict[str, Any]]) -> dict[str, Any]:
    """Picks the text field and the fields worth grouping by from a sample of records."""
    stats: dict[str, FieldStats] = {}
    for record in sample:
        for name, value in _scalar_fields(record):
            entry = stats.setdefault(name, FieldStats(name))
            entry.count += 1
            if isinstance(value, str):
                entry.text_length += len(value)
            entry.values[str(value)] += 1
    strings = [entry for entry in stats.values() if entry.text_length > 0]
    text = "text" if "text" in stats else None
    if text is None and strings:
        text = max(strings, key=lambda entry: entry.text_length / entry.count).name
    groups = [
        {"name": entry.name, "distinct": len(entry.values)}
        for entry in stats.values()
        if entry.name != text
        and entry.count >= len(sample) // 2
        and 1 < len(entry.values) <= MAX_GROUPS
        and len(entry.values) < max(2, entry.count // 2)
    ]
    return {"text": text, "groups": sorted(groups, key=lambda entry: entry["distinct"])}


def length_bins() -> list[int]:
    """Document length bin edges in characters: 0, then powers of two up to 16M."""
    return [0, *[2**power for power in range(0, 25)]]


@dataclass
class Totals:
    documents: int = 0
    characters: int = 0
    bytes: int = 0
    tokens: int = 0

    def add(self, characters: int, size: int, tokens: int) -> None:
        self.documents += 1
        self.characters += characters
        self.bytes += size
        self.tokens += tokens

    def report(self, tokens: bool) -> dict[str, Any]:
        return {
            "documents": self.documents,
            "characters": self.characters,
            "bytes": self.bytes,
            "tokens": self.tokens if tokens else None,
        }


@method("dataset.fields")
def fields(path: str) -> dict[str, Any]:
    """The detected text field and candidate group fields of a dataset."""
    sample: list[dict[str, Any]] = []
    for file in data_files(Path(path)):
        for record in records(file):
            sample.append(record)
            if len(sample) >= SAMPLE:
                break
        if len(sample) >= SAMPLE:
            break
    return detect_fields(sample)


@method("dataset.profile")
def profile(
    path: str,
    textField: str | None = None,
    groupField: str | None = None,
    tokenizer: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    if limit < 1:
        raise EngineError("The document limit must be positive", INVALID_PARAMS)
    files = data_files(Path(path))
    text_field = textField or fields(path)["text"]
    if not text_field:
        raise EngineError("No text field found")

    encode: Callable[[list[str]], list[int]] | None = None
    if tokenizer is not None:
        from .tokenizer import load

        loaded, _raw = load(tokenizer)

        def count_tokens(texts: list[str]) -> list[int]:
            batch = loaded.encode_batch(texts, add_special_tokens=False)
            return [len(item.ids) for item in batch]

        encode = count_tokens

    edges = length_bins()
    histogram = [0] * len(edges)
    total = Totals()
    groups: dict[str, Totals] = {}
    per_file: list[dict[str, Any]] = []
    complete = True
    pending: list[tuple[str, str]] = []

    def flush() -> None:
        counts = encode([text for text, _ in pending]) if encode else [0] * len(pending)
        for (text, group), tokens in zip(pending, counts, strict=True):
            characters = len(text)
            size = len(text.encode("utf-8"))
            total.add(characters, size, tokens)
            groups.setdefault(group, Totals()).add(characters, size, tokens)
            bin_index = (
                0 if characters == 0 else min(len(edges) - 1, int(math.log2(characters)) + 1)
            )
            histogram[bin_index] += 1
        pending.clear()

    for file in files:
        documents = 0
        for record in records(file):
            if total.documents + len(pending) >= limit:
                complete = False
                break
            text = lookup(record, text_field)
            if not isinstance(text, str):
                continue
            group = "All" if groupField is None else str(lookup(record, groupField) or "None")
            pending.append((text, group))
            documents += 1
            if len(pending) >= TOKEN_BATCH:
                flush()
        flush()
        per_file.append({"path": str(file), "documents": documents, "size": file.stat().st_size})
        if not complete:
            break

    ranked = sorted(groups.items(), key=lambda item: item[1].characters, reverse=True)
    shown = ranked[:MAX_GROUPS]
    rest = ranked[MAX_GROUPS:]
    group_reports = [{"name": name, **totals.report(encode is not None)} for name, totals in shown]
    if rest:
        other = Totals()
        for _, totals in rest:
            other.documents += totals.documents
            other.characters += totals.characters
            other.bytes += totals.bytes
            other.tokens += totals.tokens
        group_reports.append({"name": f"Other {len(rest)}", **other.report(encode is not None)})

    return {
        "files": per_file,
        "fileCount": len(files),
        "textField": text_field,
        "groupField": groupField,
        "complete": complete,
        "limit": limit,
        **total.report(encode is not None),
        "groups": group_reports,
        "lengths": {"edges": edges, "counts": histogram},
    }
