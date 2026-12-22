from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

tokenizers = pytest.importorskip("tokenizers")

from trainloss_engine import tokenizer as tok  # noqa: E402
from trainloss_engine.rpc import EngineError  # noqa: E402

CORPUS = ["the cat sat on the mat", "the hat is on the cat", "that cat"] * 20


@pytest.fixture
def model(tmp_path: Path) -> dict[str, str]:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<s>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    bpe.train_from_iterator(CORPUS, trainer)
    bpe.save(str(tmp_path / "tokenizer.json"))
    tok._cache.clear()
    return {"kind": "local", "path": str(tmp_path)}


def test_trace_lists_tokens_with_offsets(model: dict[str, str]) -> None:
    result = tok.trace(model, "the cat sat")
    assert result["model"] == "BPE"
    assert [token["text"] for token in result["tokens"]] == ["the", " cat", " sat"]
    assert result["tokens"][1]["start"] == 3
    assert result["tokens"][1]["piece"] == "Ġcat"
    assert [entry["text"] for entry in result["preTokens"]] == ["the", "Ġcat", "Ġsat"]


def test_merges_build_each_word(model: dict[str, str]) -> None:
    result = tok.trace(model, "the cat")
    steps = result["merges"][1]
    assert steps[0] == ["Ġ", "c", "a", "t"]
    assert steps[-1] == ["Ġcat"]
    # Each step joins at least one pair, so the piece count shrinks.
    assert all(len(after) < len(before) for before, after in itertools.pairwise(steps))


def test_replay_merges_stops_without_a_rule() -> None:
    assert tok.replay_merges("ab", {}, {}) == [["a", "b"]]
    assert tok.replay_merges("abab", {("a", "b"): 0}, {}) == [["a", "b", "a", "b"], ["ab", "ab"]]


def test_info_reports_special_tokens(model: dict[str, str]) -> None:
    info = tok.info(model)
    assert info["specialTokens"] == [{"id": 0, "text": "<s>"}]
    # 256 byte symbols, the special token and the merges the small corpus allows.
    assert 257 < info["vocabSize"] <= 300


def test_reads_the_type_of_a_model_that_leaves_it_out(model: dict[str, str]) -> None:
    path = Path(model["path"]) / "tokenizer.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["model"]["type"]
    path.write_text(json.dumps(raw), encoding="utf-8")
    tok._cache.clear()
    assert tok.info(model)["model"] == "BPE"
    assert tok.trace(model, "the cat")["merges"] is not None


def test_tells_each_type_from_its_fields() -> None:
    assert tok.model_type({"vocab": [["a", -1.0]], "unk_id": 0}) == "Unigram"
    assert tok.model_type({"vocab": {"a": 0}, "max_input_chars_per_word": 100}) == "WordPiece"
    assert tok.model_type({"vocab": {"a": 0}, "unk_token": "[UNK]"}) == "WordLevel"
    assert tok.model_type({}) == "Unknown"


def test_missing_tokenizer(tmp_path: Path) -> None:
    with pytest.raises(EngineError, match=r"no tokenizer\.json"):
        tok.trace({"kind": "local", "path": str(tmp_path)}, "text")


def test_align_finds_decoded_pieces() -> None:
    assert tok.align("the cat", ["the", " cat"]) == [(0, 3), (3, 7)]
    # SentencePiece decoders drop the leading space of a lone piece.
    assert tok.align("a cat", ["a", "cat"]) == [(0, 1), (2, 5)]
    assert tok.align("x", ["", "x", "?"]) == [(0, 0), (0, 1), None]
