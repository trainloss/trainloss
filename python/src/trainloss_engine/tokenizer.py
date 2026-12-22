"""Tokenizer traces: every step from text to token IDs.

Uses the `tokenizers` package with a model's `tokenizer.json`. For BPE tokenizers the
trace also replays the merges that build each word, using the model's merge table.

`tokenizers` 1.0 no longer exposes offsets, normalization or pre-tokenization. With it,
traces list token IDs and pieces, and offsets come from aligning decoded pieces with
the input text.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from .rpc import INVALID_PARAMS, EngineError, method

HUB = "https://huggingface.co"
MAX_TEXT = 20_000
MAX_MERGE_WORDS = 64

_cache: dict[tuple[str, ...], tuple[Any, dict[str, Any]]] = {}
_lock = threading.Lock()


def _read_tokenizer_json(source: dict[str, Any]) -> tuple[tuple[str, ...], str]:
    kind = source.get("kind")
    if kind == "local" and isinstance(source.get("path"), str):
        path = Path(source["path"]) / "tokenizer.json"
        if not path.is_file():
            raise EngineError("The model folder has no tokenizer.json")
        return ("local", str(path), str(path.stat().st_mtime_ns)), path.read_text(encoding="utf-8")
    if kind == "hub" and isinstance(source.get("repo"), str):
        revision = str(source.get("revision") or "main")
        url = f"{HUB}/{source['repo']}/resolve/{revision}/tokenizer.json"
        headers = {"User-Agent": "trainloss-engine"}
        token = os.environ.get("HF_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=120
            ) as response:
                text: str = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise EngineError("The repository has no tokenizer.json") from error
            raise
        return ("hub", source["repo"], revision), text
    raise EngineError("Unknown model source", INVALID_PARAMS)


def load(source: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Returns the tokenizer and its parsed JSON, cached per source."""
    with _lock:
        for key, value in _cache.items():
            if key[0] == source.get("kind") and key[1] in (source.get("repo"), _local_key(source)):
                return value
    key, raw = _read_tokenizer_json(source)
    tokenizer: Any = Tokenizer.from_str(raw)
    # tokenizers 1.0 encodes through a compiled copy.
    loaded = (tokenizer if hasattr(tokenizer, "encode") else tokenizer.compile(), json.loads(raw))
    with _lock:
        _cache[key] = loaded
    return loaded


def _local_key(source: dict[str, Any]) -> str | None:
    path = source.get("path")
    return str(Path(path) / "tokenizer.json") if isinstance(path, str) else None


def _merge_ranks(model: dict[str, Any]) -> dict[tuple[str, str], int]:
    ranks: dict[tuple[str, str], int] = {}
    for rank, merge in enumerate(model.get("merges") or []):
        # Older files store "a b"; newer ones store ["a", "b"].
        left, right = merge.split(" ", 1) if isinstance(merge, str) else merge
        ranks[(left, right)] = rank
    return ranks


def replay_merges(
    word: str, ranks: dict[tuple[str, str], int], vocab: dict[str, int]
) -> list[list[str]]:
    """Applies the lowest-ranked merge until none applies, recording each step."""
    parts = list(word)
    steps = [parts[:]]
    while len(parts) > 1:
        best: tuple[int, int] | None = None
        for index in range(len(parts) - 1):
            rank = ranks.get((parts[index], parts[index + 1]))
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, index)
        if best is None:
            break
        pair = (parts[best[1]], parts[best[1] + 1])
        merged: list[str] = []
        index = 0
        while index < len(parts):
            if index < len(parts) - 1 and (parts[index], parts[index + 1]) == pair:
                merged.append(parts[index] + parts[index + 1])
                index += 2
            else:
                merged.append(parts[index])
                index += 1
        parts = merged
        steps.append(parts[:])
    return steps


def align(text: str, pieces: list[str]) -> list[tuple[int, int] | None]:
    """Finds where each decoded piece sits in the text, in order."""
    offsets: list[tuple[int, int] | None] = []
    cursor = 0
    for piece in pieces:
        if not piece:
            offsets.append((cursor, cursor))
            continue
        for candidate in (piece, piece.lstrip(), piece.strip()):
            if candidate and text.startswith(candidate, cursor):
                offsets.append((cursor, cursor + len(candidate)))
                cursor += len(candidate)
                break
            found = text.find(candidate, cursor, cursor + len(candidate) + 8) if candidate else -1
            if found != -1:
                offsets.append((found, found + len(candidate)))
                cursor = found + len(candidate)
                break
        else:
            offsets.append(None)
    return offsets


def model_type(model: dict[str, Any]) -> str:
    """The tokenizer model's type. Older files, such as GPT-2's, leave it out, and the
    tokenizers library tells it from the fields: merges for BPE, a list of scored pieces for
    Unigram, a word length limit for WordPiece and a plain vocabulary for WordLevel."""
    kind = model.get("type")
    if isinstance(kind, str) and kind:
        return kind
    if "merges" in model:
        return "BPE"
    vocab = model.get("vocab")
    if isinstance(vocab, list):
        return "Unigram"
    if "max_input_chars_per_word" in model:
        return "WordPiece"
    if isinstance(vocab, dict):
        return "WordLevel"
    return "Unknown"


def _special_ids(tokenizer: Any) -> set[int]:
    decoder = tokenizer.get_added_tokens_decoder()
    return {token_id for token_id, token in decoder.items() if token.special}


@method("tokenizer.info")
def info(source: dict[str, Any]) -> dict[str, Any]:
    tokenizer, raw = load(source)
    model = raw.get("model") or {}
    added = raw.get("added_tokens") or []
    return {
        "model": model_type(model),
        "vocabSize": tokenizer.get_vocab_size(with_added_tokens=True),
        "normalizer": (raw.get("normalizer") or {}).get("type"),
        "preTokenizer": (raw.get("pre_tokenizer") or {}).get("type"),
        "specialTokens": [
            {"id": entry["id"], "text": entry["content"]} for entry in added if entry.get("special")
        ],
    }


@method("tokenizer.trace")
def trace(source: dict[str, Any], text: str, specialTokens: bool = True) -> dict[str, Any]:
    if len(text) > MAX_TEXT:
        raise EngineError(f"Text longer than {MAX_TEXT:,} characters", INVALID_PARAMS)
    tokenizer, raw = load(source)
    detailed = hasattr(tokenizer, "pre_tokenizer")

    normalized: str | None = None
    pre_tokens: list[tuple[str, tuple[int, int]]] | None = None
    if detailed:
        normalized = tokenizer.normalizer.normalize_str(text) if tokenizer.normalizer else text
        if tokenizer.pre_tokenizer:
            pre_tokens = tokenizer.pre_tokenizer.pre_tokenize_str(normalized)
        else:
            pre_tokens = [(normalized, (0, len(normalized)))]

    encoding = tokenizer.encode(text, add_special_tokens=specialTokens)
    ids: list[int] = list(encoding.ids)
    texts = [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in ids]
    if detailed:
        pieces = list(encoding.tokens)
        offsets: list[tuple[int, int] | None] = [tuple(pair) for pair in encoding.offsets]
        specials = [bool(flag) for flag in encoding.special_tokens_mask]
    else:
        pieces = list(tokenizer.decode_tokens(ids, skip_special_tokens=False))
        special_ids = _special_ids(tokenizer)
        specials = [token_id in special_ids for token_id in ids]
        offsets = align(
            text,
            [("" if special else piece) for piece, special in zip(texts, specials, strict=True)],
        )

    tokens = []
    for token_id, piece, decoded, offset, special in zip(
        ids, pieces, texts, offsets, specials, strict=True
    ):
        tokens.append(
            {
                "id": token_id,
                "piece": piece,
                "text": decoded,
                "start": offset[0] if offset else None,
                "end": offset[1] if offset else None,
                "special": special,
            }
        )

    model = raw.get("model") or {}
    result: dict[str, Any] = {
        "model": model_type(model),
        "vocabSize": tokenizer.get_vocab_size(with_added_tokens=True),
        "normalized": normalized,
        "preTokens": (
            [{"text": piece, "start": start, "end": end} for piece, (start, end) in pre_tokens]
            if pre_tokens is not None
            else None
        ),
        "tokens": tokens,
        "merges": None,
    }
    if result["model"] == "BPE" and pre_tokens is not None:
        ranks = _merge_ranks(model)
        vocab = model.get("vocab") or {}
        words = [piece for piece, _ in pre_tokens[:MAX_MERGE_WORDS]]
        if model.get("ignore_merges"):
            result["merges"] = [
                [[word]] if word in vocab else replay_merges(word, ranks, vocab) for word in words
            ]
        else:
            result["merges"] = [replay_merges(word, ranks, vocab) for word in words]
    return result
