from __future__ import annotations

import base64
import gzip
import json
import zlib
from pathlib import Path
from typing import Any

import pytest

from trainloss_engine import dataset_rows
from trainloss_engine.rpc import EngineError


def write_jsonl(path: Path, rows: list[Any]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def png(width: int, height: int) -> bytes:
    """A black picture, small enough to write by hand."""

    def chunk(name: bytes, data: bytes) -> bytes:
        check = zlib.crc32(name + data).to_bytes(4, "big")
        return len(data).to_bytes(4, "big") + name + data + check

    size = width.to_bytes(4, "big") + height.to_bytes(4, "big")
    lines = zlib.compress((b"\x00" + b"\x00" * width) * height)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", size + b"\x08\x00\x00\x00\x00")
        + chunk(b"IDAT", lines)
        + chunk(b"IEND", b"")
    )


def test_pages_through_json_lines(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "train.jsonl", [{"text": f"row {n}", "n": n} for n in range(250)])
    first = dataset_rows.rows(str(path))
    assert first["files"] == ["train.jsonl"]
    assert first["columns"] == [
        {"name": "text", "kind": "text", "type": "string"},
        {"name": "n", "kind": "number", "type": "int"},
    ]
    assert len(first["rows"]) == 100
    assert first["rows"][0] == {"index": 0, "cells": ["row 0", 0], "cut": []}
    assert first["total"] == 250
    last = dataset_rows.rows(str(path), offset=200)
    assert [row["index"] for row in last["rows"]] == list(range(200, 250))


def test_finds_far_rows_from_a_remembered_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dataset_rows, "STEP", 10)
    path = write_jsonl(tmp_path / "train.jsonl", [{"n": n} for n in range(95)])
    assert dataset_rows.rows(str(path), limit=5)["total"] == 95
    marks = dataset_rows._marks[path]
    assert len(marks.starts) == 10
    # Row 70 starts where the eighth place says it does.
    with path.open("rb") as handle:
        handle.seek(marks.starts[7])
        assert json.loads(handle.readline()) == {"n": 70}
    page = dataset_rows.rows(str(path), offset=73, limit=5)
    assert [row["cells"] for row in page["rows"]] == [[73], [74], [75], [76], [77]]
    # A changed file is read again.
    write_jsonl(path, [{"n": n} for n in range(12)])
    assert dataset_rows.rows(str(path), offset=10)["total"] == 12


def test_blank_lines_are_no_rows_in_json_lines_but_are_in_text(tmp_path: Path) -> None:
    (tmp_path / "a.jsonl").write_text('{"n": 1}\n\n   \n{"n": 2}\n', encoding="utf-8")
    (tmp_path / "b.txt").write_text("First Citizen:\n\nBefore we proceed\n", encoding="utf-8")
    lines = dataset_rows.rows(str(tmp_path))
    assert lines["files"] == ["a.jsonl", "b.txt"]
    assert [row["cells"] for row in lines["rows"]] == [[1], [2]]
    text = dataset_rows.rows(str(tmp_path), file="b.txt")
    assert [row["cells"] for row in text["rows"]] == [
        ["First Citizen:"],
        [""],
        ["Before we proceed"],
    ]
    assert text["total"] == 3


def test_reads_packed_files_and_lists(tmp_path: Path) -> None:
    with gzip.open(tmp_path / "a.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write('{"n": 1}\n{"n": 2}\n')
    (tmp_path / "b.json").write_text('[{"x": 1.5}, "alone"]', encoding="utf-8")
    assert dataset_rows.rows(str(tmp_path), offset=1)["rows"][0]["cells"] == [2]
    listed = dataset_rows.rows(str(tmp_path), file="b.json")
    assert [column["name"] for column in listed["columns"]] == ["x", "value"]
    assert [row["cells"] for row in listed["rows"]] == [[1.5, None], [None, "alone"]]


def test_searches_every_value_whatever_its_case(tmp_path: Path) -> None:
    path = write_jsonl(
        tmp_path / "train.jsonl",
        [
            {"text": "Lily found a Needle", "meta": {"tags": ["sewing"]}},
            {"text": "a red car", "meta": {"tags": ["speed"]}},
            {"text": "no needles here", "meta": {"tags": []}},
            {"text": "café", "meta": {"tags": ["Needlework"]}},
        ],
    )

    def found(query: str, **page: int) -> list[int]:
        return [row["index"] for row in dataset_rows.rows(str(path), query=query, **page)["rows"]]

    assert found("needle") == [0, 2, 3]
    assert found("needle", offset=1, limit=1) == [2]
    # Written as an escape in the file.
    assert found("CAFÉ") == [3]
    assert found("needle found") == []
    result = dataset_rows.rows(str(path), query="needle")
    assert result["total"] == 3 and result["searched"] is None


def test_a_long_search_says_how_far_it_got(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dataset_rows, "STEP", 10)
    monkeypatch.setattr(dataset_rows, "SEARCH_SECONDS", -1.0)
    path = write_jsonl(tmp_path / "train.jsonl", [{"n": n} for n in range(95)])
    result = dataset_rows.rows(str(path), query="4")
    assert result["searched"] == 10
    assert result["total"] is None
    assert [row["index"] for row in result["rows"]] == [4]


def test_cells_carry_what_json_can(tmp_path: Path) -> None:
    long = "x" * (dataset_rows.MAX_CELL + 5)
    row = {"long": long, "big": 2**60, "list": [1, None], "flag": True, "none": None}
    path = write_jsonl(tmp_path / "train.jsonl", [row])
    page = dataset_rows.rows(str(path))
    [shown] = page["rows"]
    assert len(shown["cells"][0]) == dataset_rows.MAX_CELL
    assert shown["cut"] == [0]
    assert shown["cells"][1:] == [str(2**60), [1, None], True, None]
    assert [column["kind"] for column in page["columns"]] == [
        "text",
        "number",
        "data",
        "boolean",
        "data",
    ]


def test_reports_what_cannot_be_read(tmp_path: Path) -> None:
    path = tmp_path / "train.jsonl"
    path.write_text('{"n": 1}\n{oops\n', encoding="utf-8")
    with pytest.raises(EngineError, match="Row 2 is not valid JSON"):
        dataset_rows.rows(str(path))
    with pytest.raises(EngineError, match="no such file"):
        dataset_rows.rows(str(path), file="../secret.jsonl")
    with pytest.raises(EngineError, match="Not a page"):
        dataset_rows.rows(str(path), offset=-1)


def test_picture_sizes() -> None:
    assert dataset_rows.picture_size(png(28, 14)) == ("png", 28, 14)
    assert dataset_rows.picture_size(b"GIF89a\x10\x00\x20\x00") == ("gif", 16, 32)
    frame = b"\xff\xc0\x00\x11\x08\x00\x20\x00\x40\x03" + b"\x00" * 9
    jpeg = b"\xff\xd8\xff\xe0\x00\x04\x00\x00" + frame
    assert dataset_rows.picture_size(jpeg) == ("jpeg", 64, 32)
    assert dataset_rows.picture_size(b"plain text") is None


def test_reads_parquet_with_labels_and_pictures(tmp_path: Path) -> None:
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    picture = png(28, 28)
    table = pyarrow.table(
        {
            "text": [f"story {n}" for n in range(500)],
            "label": [n % 2 for n in range(500)],
            "image": [{"bytes": picture, "path": None}] * 500,
            "score": [n / 4 for n in range(500)],
        }
    )
    features = {
        "label": {"names": ["cat", "dog"], "_type": "ClassLabel"},
        "image": {"_type": "Image"},
    }
    table = table.replace_schema_metadata(
        {"huggingface": json.dumps({"info": {"features": features}})}
    )
    parquet.write_table(table, tmp_path / "train.parquet", row_group_size=120)
    page = dataset_rows.rows(str(tmp_path), offset=355, limit=10)
    assert page["total"] == 500
    assert page["columns"] == [
        {"name": "text", "kind": "text", "type": "string"},
        {"name": "label", "kind": "label", "type": "label", "labels": ["cat", "dog"]},
        {"name": "image", "kind": "image", "type": "image"},
        {"name": "score", "kind": "number", "type": "double"},
    ]
    assert [row["index"] for row in page["rows"]] == list(range(355, 365))
    text, label, image, score = page["rows"][0]["cells"]
    assert (text, label, score) == ("story 355", 1, 88.75)
    assert image["width"] == 28
    assert base64.b64decode(image["src"].split(",")[1]) == picture

    found = dataset_rows.rows(str(tmp_path), query="STORY 49")
    assert [row["index"] for row in found["rows"]] == [49, *range(490, 500)]
    assert found["total"] == 11
