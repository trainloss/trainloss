"""Pages through the rows of a local dataset, the way its author would look at it.

`dataset.rows` gives one page of one file. A JSON Lines or JSON record and a Parquet row are
one row each, and so is a line of a text file. The answer has the shape the app also gets
from the Hugging Face Hub, so both are drawn by the same table.

A page far into a large file has to be found first. Parquet files say how many rows each
part of them holds. For the others the engine remembers where rows start as it goes through
them, so only the first look at a place takes long.
"""

from __future__ import annotations

import base64
import gzip
import json
import math
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dataset import data_files, file_format
from .rpc import INVALID_PARAMS, EngineError, MissingDependency, method

MAX_PAGE = 200
# Characters of one cell that are sent. The rest is marked as cut.
MAX_CELL = 20_000
MAX_PICTURE = 4 * 1024 * 1024
# Rows between the places remembered in a file.
STEP = 1000
# Time spent counting rows beyond the page asked for, and searching for a text.
COUNT_SECONDS = 1.0
SEARCH_SECONDS = 8.0

Row = tuple[int, dict[str, Any]]


@dataclass
class Marks:
    """Where every STEPth row of a file starts, as far as the file has been read."""

    state: tuple[int, int]
    starts: list[int] = field(default_factory=lambda: [0])
    total: int | None = None


_marks: dict[Path, Marks] = {}
_lock = threading.Lock()


def _marks_of(path: Path) -> Marks:
    """The places known in a file, forgotten when the file has changed."""
    info = path.stat()
    state = (info.st_size, info.st_mtime_ns)
    with _lock:
        known = _marks.get(path)
        if known is None or known.state != state:
            known = _marks[path] = Marks(state)
        return known


class LineFile:
    """A file with a row on each line: JSON Lines, where blank lines do not count, or text."""

    def __init__(self, path: Path, parse: Callable[[bytes, int], dict[str, Any]], blank: bool):
        self.path = path
        self.parse = parse
        self.blank = blank
        self.packed = path.name.lower().endswith(".gz")
        self.marks = _marks_of(path)

    def lines(self, first: int) -> Iterator[tuple[int, bytes]]:
        """The rows from the last remembered place before `first`, unparsed."""
        marks = self.marks
        at = min(first // STEP, len(marks.starts) - 1)
        row = at * STEP
        opener: Any = gzip.open if self.packed else open
        with opener(self.path, "rb") as handle:
            place = marks.starts[at]
            handle.seek(place)
            for line in handle:
                start = place
                place += len(line)
                if not self.blank and not line.strip():
                    continue
                if row % STEP == 0:
                    with _lock:
                        # Another request may be going through the same file.
                        if row == len(marks.starts) * STEP:
                            marks.starts.append(start)
                yield row, line
                row += 1
        marks.total = row

    def rows(self, first: int) -> Iterator[Row]:
        for row, line in self.lines(first):
            if row >= first:
                yield row, self.parse(line, row)

    def matches(self, words: str) -> Iterator[Row | None]:
        # Most lines are ruled out before they are parsed. Characters that JSON may write
        # another way could be missed like that, so with those every line is parsed.
        quick = words.encode() if words.isascii() and words.isprintable() else None
        if quick and any(mark in words for mark in '"\\/'):
            quick = None
        for row, line in self.lines(0):
            if quick and quick not in line.lower():
                yield None
                continue
            value = self.parse(line, row)
            yield (row, value) if holds(value, words) else None

    def count(self, seconds: float) -> int | None:
        """How many rows there are, when they can be counted in the time given."""
        if self.marks.total is None:
            until = time.monotonic() + seconds
            for row, _line in self.lines((len(self.marks.starts) - 1) * STEP):
                if row % STEP == 0 and time.monotonic() > until:
                    break
        return self.marks.total

    def columns(self) -> list[dict[str, Any]] | None:
        return None


class ListFile:
    """A JSON file that holds a list of records, or a single one."""

    def __init__(self, path: Path):
        opener: Any = gzip.open if path.name.lower().endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            value = json.load(handle)
        self.items = [as_record(item) for item in (value if isinstance(value, list) else [value])]

    def rows(self, first: int) -> Iterator[Row]:
        yield from enumerate(self.items[first:], first)

    def matches(self, words: str) -> Iterator[Row | None]:
        for row, value in enumerate(self.items):
            yield (row, value) if holds(value, words) else None

    def count(self, _seconds: float) -> int | None:
        return len(self.items)

    def columns(self) -> list[dict[str, Any]] | None:
        return None


class ParquetFile:
    def __init__(self, path: Path):
        try:
            import pyarrow.parquet as parquet
        except ModuleNotFoundError as error:
            raise MissingDependency(["pyarrow"], "Reading Parquet files") from error
        self.reader: Any = parquet.ParquetFile
        self.path = path
        with self.open() as table:
            self.schema = table.schema_arrow
            meta = table.metadata
            self.groups = [meta.row_group(at).num_rows for at in range(meta.num_row_groups)]

    def open(self) -> Any:
        return self.reader(self.path)

    def rows(self, first: int) -> Iterator[Row]:
        # Parts of the file before the page are passed over without being read.
        row = 0
        skipped = 0
        while skipped < len(self.groups) and row + self.groups[skipped] <= first:
            row += self.groups[skipped]
            skipped += 1
        wanted = list(range(skipped, len(self.groups)))
        if not wanted:
            return
        with self.open() as table:
            for batch in table.iter_batches(batch_size=MAX_PAGE, row_groups=wanted):
                if row + batch.num_rows > first:
                    begin = max(0, first - row)
                    yield from enumerate(batch.slice(begin).to_pylist(), row + begin)
                row += batch.num_rows

    def matches(self, words: str) -> Iterator[Row | None]:
        import pyarrow.compute as compute
        import pyarrow.types as types

        texts = [
            at
            for at, kind in enumerate(self.schema.types)
            if types.is_string(kind) or types.is_large_string(kind)
        ]
        nested = len(texts) < len(self.schema.types)
        row = 0
        with self.open() as table:
            for batch in table.iter_batches(batch_size=1024):
                found: set[int] = set()
                for at in texts:
                    mask = compute.match_substring(batch.column(at), words, ignore_case=True)
                    found.update(compute.indices_nonzero(mask).to_pylist())
                for at in range(batch.num_rows):
                    # Numbers and lists are looked at one by one, which takes longer.
                    if at in found or nested:
                        value = batch.slice(at, 1).to_pylist()[0]
                        if at in found or holds(value, words):
                            yield row + at, value
                            continue
                    yield None
                row += batch.num_rows

    def count(self, _seconds: float) -> int | None:
        return sum(self.groups)

    def columns(self) -> list[dict[str, Any]] | None:
        features: dict[str, Any] = {}
        metadata = self.schema.metadata or {}
        try:
            stored = json.loads(metadata.get(b"huggingface", b"{}"))
            features = stored.get("info", {}).get("features", {}) or {}
        except (ValueError, AttributeError):
            pass
        return [
            arrow_column(entry.name, str(entry.type), features.get(entry.name))
            for entry in self.schema
        ]


def arrow_column(name: str, type_name: str, feature: Any) -> dict[str, Any]:
    """A column by its Arrow type, or by what the Hugging Face libraries say it holds."""
    made = feature.get("_type") if isinstance(feature, dict) else None
    if made == "ClassLabel" and isinstance(feature.get("names"), list):
        return {"name": name, "kind": "label", "type": "label", "labels": feature["names"]}
    if made in ("Image", "Audio"):
        return {"name": name, "kind": made.lower(), "type": made.lower()}
    if type_name in ("string", "large_string", "string_view"):
        return {"name": name, "kind": "text", "type": "string"}
    if type_name.startswith(("int", "uint", "float", "double", "half", "decimal")):
        return {"name": name, "kind": "number", "type": type_name}
    if type_name == "bool":
        return {"name": name, "kind": "boolean", "type": "bool"}
    if type_name.startswith(("date", "time", "duration")):
        return {"name": name, "kind": "text", "type": type_name}
    short = type_name.split("<")[0]
    return {"name": name, "kind": "data", "type": "list" if "list" in short else short}


def as_record(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {"value": value}


def _parse_json(line: bytes, row: int) -> dict[str, Any]:
    try:
        return as_record(json.loads(line))
    except ValueError as error:
        raise EngineError(f"Row {row + 1:,} is not valid JSON") from error


def _parse_text(line: bytes, _row: int) -> dict[str, Any]:
    return {"text": line.decode("utf-8", errors="replace").rstrip("\r\n")}


def open_rows(path: Path) -> LineFile | ListFile | ParquetFile:
    kind = file_format(path)
    if kind == "parquet":
        return ParquetFile(path)
    if kind == "json":
        return ListFile(path)
    if kind == "jsonl":
        return LineFile(path, _parse_json, blank=False)
    return LineFile(path, _parse_text, blank=True)


def holds(value: Any, words: str) -> bool:
    """Whether a value has the words in it anywhere, whatever their case."""
    if isinstance(value, str):
        return words in value.lower()
    if isinstance(value, dict):
        return any(holds(item, words) for item in value.values())
    if isinstance(value, list):
        return any(holds(item, words) for item in value)
    if value is None or isinstance(value, (bytes, bool)):
        return False
    return words in str(value).lower()


def picture_size(data: bytes) -> tuple[str, int, int] | None:
    """The type, width and height of a PNG, JPEG, GIF or WebP picture."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return "png", int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if data[:3] == b"GIF" and len(data) >= 10:
        return "gif", int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp", 0, 0
    if data[:2] != b"\xff\xd8":
        return None
    at = 2
    while at + 9 <= len(data) and data[at] == 0xFF:
        marker = data[at + 1]
        # The frame header holds the size. These other markers share its range of numbers.
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = (int.from_bytes(data[at + n : at + n + 2], "big") for n in (5, 7))
            return "jpeg", width, height
        at += 2 + int.from_bytes(data[at + 2 : at + 4], "big")
    return "jpeg", 0, 0


def picture(value: Any) -> dict[str, Any] | None:
    """A picture stored in a row, as the Hugging Face libraries store them or as plain bytes."""
    data = value.get("bytes") if isinstance(value, dict) else value
    if not isinstance(data, bytes) or len(data) > MAX_PICTURE:
        return None
    found = picture_size(data)
    if found is None:
        return None
    kind, width, height = found
    source = f"data:image/{kind};base64,{base64.b64encode(data).decode('ascii')}"
    return {"src": source, "width": width, "height": height}


def plain(value: Any) -> Any:
    """A value as JSON can carry it."""
    if value is None or isinstance(value, (str, bool, int)):
        # Larger whole numbers would lose their last digits in the window.
        big = isinstance(value, int) and not isinstance(value, bool) and abs(value) > 2**53
        return str(value) if big else value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, bytes):
        return f"{len(value):,} bytes"
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def cell(value: Any) -> tuple[Any, bool]:
    """What is sent for a value, and whether some of it was left out."""
    if isinstance(value, (dict, bytes)):
        shown = picture(value)
        if shown:
            return shown, False
    simple = plain(value)
    if isinstance(simple, str):
        return simple[:MAX_CELL], len(simple) > MAX_CELL
    if isinstance(simple, (dict, list)):
        text = json.dumps(simple, ensure_ascii=False)
        if len(text) > MAX_CELL:
            return text[:MAX_CELL], True
    return simple, False


def guess_columns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Columns in the order they first appear, with the kind most of their values are."""
    names = list(dict.fromkeys(name for row in rows for name in row))
    return [guess_column(name, [row[name] for row in rows if name in row]) for name in names]


def guess_column(name: str, values: list[Any]) -> dict[str, Any]:
    present = [value for value in values if value is not None]
    if any(picture(value) for value in present[:1] if isinstance(value, (dict, bytes))):
        return {"name": name, "kind": "image", "type": "image"}
    checks: list[tuple[str, str, Callable[[Any], bool]]] = [
        ("boolean", "bool", lambda value: isinstance(value, bool)),
        ("number", "int", lambda value: type(value) is int),
        ("number", "float", lambda value: type(value) in (int, float)),
        ("text", "string", lambda value: isinstance(value, str)),
        ("data", "list", lambda value: isinstance(value, list)),
        ("data", "object", lambda value: isinstance(value, dict)),
    ]
    for kind, type_name, check in checks:
        if present and all(check(value) for value in present):
            return {"name": name, "kind": kind, "type": type_name}
    return {"name": name, "kind": "data", "type": "mixed" if present else "none"}


@method("dataset.rows")
def rows(
    path: str,
    file: str | None = None,
    offset: int = 0,
    limit: int = 100,
    query: str = "",
) -> dict[str, Any]:
    """One page of the rows in one of a dataset's files, or of those that hold a text."""
    if offset < 0 or not 1 <= limit <= MAX_PAGE:
        raise EngineError("Not a page of rows", INVALID_PARAMS)
    root = Path(path)
    files = data_files(root)
    base = root if root.is_dir() else root.parent
    names = [entry.relative_to(base).as_posix() for entry in files]
    name = names[0] if file is None else file
    if name not in names:
        raise EngineError("The dataset has no such file", INVALID_PARAMS)
    source = open_rows(files[names.index(name)])

    page: list[Row] = []
    total: int | None = None
    searched: int | None = None
    words = query.strip().lower()
    if words:
        until = time.monotonic() + SEARCH_SECONDS
        found = 0
        for looked, match in enumerate(source.matches(words), 1):
            if match:
                if offset <= found < offset + limit:
                    page.append(match)
                found += 1
                if found > offset + limit:
                    break
            if looked % STEP == 0 and time.monotonic() > until:
                searched = looked
                break
        else:
            total = found
    else:
        for entry in source.rows(offset):
            page.append(entry)
            if len(page) == limit:
                break
        total = source.count(COUNT_SECONDS)

    columns = source.columns() or guess_columns([value for _, value in page])
    shown = []
    for index, value in page:
        cells = [cell(value.get(column["name"])) for column in columns]
        shown.append(
            {
                "index": index,
                "cells": [sent for sent, _ in cells],
                "cut": [at for at, (_, cut) in enumerate(cells) if cut],
            }
        )
    return {
        "files": names,
        "file": name,
        "columns": columns,
        "rows": shown,
        "total": total,
        "searched": searched,
    }
