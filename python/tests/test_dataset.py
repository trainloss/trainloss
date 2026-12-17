from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from trainloss_engine import dataset
from trainloss_engine.rpc import EngineError

PILE_STYLE = [
    {"text": "alpha " * 10, "meta": "{'pile_set_name': 'Pile-CC'}"},
    {"text": "beta " * 3, "meta": "{'pile_set_name': 'ArXiv'}"},
    {"text": "gamma " * 20, "meta": "{'pile_set_name': 'Pile-CC'}"},
    {"text": "", "meta": "{'pile_set_name': 'ArXiv'}"},
]


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_detects_text_and_group_fields(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "train.jsonl", PILE_STYLE * 10)
    detected = dataset.fields(str(tmp_path))
    assert detected["text"] == "text"
    assert detected["groups"] == [{"name": "meta.pile_set_name", "distinct": 2}]


def test_profile_groups_by_a_field_inside_a_dictionary_string(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "train.jsonl", PILE_STYLE)
    result = dataset.profile(str(path), groupField="meta.pile_set_name")
    assert result["documents"] == 4
    assert result["characters"] == 60 + 15 + 120
    assert result["complete"] is True
    groups = {group["name"]: group for group in result["groups"]}
    assert groups["Pile-CC"]["documents"] == 2
    assert groups["Pile-CC"]["characters"] == 180
    assert groups["ArXiv"]["characters"] == 15
    assert result["tokens"] is None
    # One empty document, the rest between 8 and 256 characters.
    counts = dict(zip(result["lengths"]["edges"], result["lengths"]["counts"], strict=True))
    assert counts[0] == 1 and counts[8] == 1 and counts[32] == 1 and counts[64] == 1


def test_profile_reads_folders_of_mixed_formats(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "a.jsonl", [{"text": "one"}, {"text": "two"}])
    with gzip.open(tmp_path / "b.json.gz", "wt", encoding="utf-8") as handle:
        json.dump([{"text": "three"}], handle)
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "c.txt").write_text("four", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("text\nfive\n", encoding="utf-8")
    result = dataset.profile(str(tmp_path))
    assert result["fileCount"] == 3
    assert result["documents"] == 4
    assert [Path(entry["path"]).name for entry in result["files"]] == [
        "a.jsonl",
        "b.json.gz",
        "c.txt",
    ]


def test_profile_stops_at_the_limit(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "train.jsonl", [{"text": str(i)} for i in range(50)])
    result = dataset.profile(str(path), limit=20)
    assert result["documents"] == 20
    assert result["complete"] is False


def test_profile_counts_tokens(tmp_path: Path) -> None:
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, "a": 1, "b": 2}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    (tmp_path / "model").mkdir()
    tokenizer.save(str(tmp_path / "model" / "tokenizer.json"))
    path = write_jsonl(tmp_path / "train.jsonl", [{"text": "a b a"}, {"text": "b c"}])
    result = dataset.profile(
        str(path), tokenizer={"kind": "local", "path": str(tmp_path / "model")}
    )
    assert result["tokens"] == 5
    assert result["groups"][0]["tokens"] == 5


def test_unsupported_paths(tmp_path: Path) -> None:
    (tmp_path / "data.csv").write_text("x", encoding="utf-8")
    with pytest.raises(EngineError, match="Unsupported"):
        dataset.profile(str(tmp_path / "data.csv"))
    with pytest.raises(EngineError, match="No JSON Lines"):
        dataset.profile(str(tmp_path))
