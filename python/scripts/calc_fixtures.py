"""Records what the engine answers for a pass looked at closely, from two tiny models, as
fixtures for the app's calculation tests.

The models are random and small (a Llama-style model with rotary positions, grouped
keys and a gated MLP, and GPT-2 with learned positions, biases and layer norms), so
the fixtures stay small. Run it again after changing what the engine records:

    python scripts/calc_fixtures.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import torch  # noqa: E402
import transformers  # noqa: E402
from test_inference import save_tokenizer  # noqa: E402

from trainloss_engine import inference, inference_detail  # noqa: E402

OUT = ROOT.parent / "apps/desktop/src/renderer/src/views/model/transformer/fixtures"
TEXT = "the cat sat"


def llama(folder: Path, vocab: int) -> None:
    config = transformers.LlamaConfig(
        vocab_size=vocab,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    transformers.LlamaForCausalLM(config).save_pretrained(folder)


def gpt2(folder: Path, vocab: int) -> None:
    config = transformers.GPT2Config(
        vocab_size=vocab, n_embd=16, n_layer=2, n_head=2, n_positions=64
    )
    transformers.GPT2LMHeadModel(config).save_pretrained(folder)


MATRICES = {
    "llama": {"q": 16, "k": 8, "v": 8, "o": 16, "gate": 24, "up": 24, "down": 16},
    "gpt2": {"q": 16, "k": 16, "v": 16, "o": 16, "up": 64, "down": 16},
}
INTERMEDIATE = {"llama": 24, "gpt2": 64}


def record(name: str, build: Any) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        torch.manual_seed(0)
        build(Path(folder), save_tokenizer(Path(folder)))
        inference.unload()
        trace = inference.trace({"kind": "local", "path": folder}, TEXT)
        tokens = len(trace["tokens"])
        layers = trace["layerCount"]
        found: dict[str, Any] = {
            "trace": trace,
            "intermediate": INTERMEDIATE[name],
            "layers": [],
            "embeddings": [],
            "output": inference_detail.output_detail(trace["id"]),
            "weights": [],
        }
        for position in range(tokens):
            found["embeddings"].append(
                {
                    "position": position,
                    "record": inference_detail.embedding_detail(trace["id"], position),
                }
            )
            for layer in range(layers):
                found["layers"].append(
                    {
                        "layer": layer,
                        "position": position,
                        "record": inference_detail.layer_detail(trace["id"], layer, position),
                    }
                )

        def weights(layer: int, matrix: str, index: int, axis: str = "row") -> None:
            found["weights"].append(
                {
                    "layer": layer,
                    "matrix": matrix,
                    "index": index,
                    "axis": axis,
                    "record": inference_detail.weights_detail(
                        trace["id"], layer, matrix, index, axis
                    ),
                }
            )

        for layer in range(layers):
            for matrix, rows in MATRICES[name].items():
                for index in range(rows):
                    weights(layer, matrix, index)
            for unit in range(INTERMEDIATE[name]):
                weights(layer, "down", unit, "column")
        ids = {token["id"] for token in trace["tokens"]}
        for index in sorted(ids):
            weights(-1, "embed", index)
        for prediction in trace["next"] or []:
            weights(-1, "unembed", prediction["id"])
        if name == "gpt2":
            for position in range(tokens):
                weights(-1, "position", position)
        return found


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, build in (("llama", llama), ("gpt2", gpt2)):
        path = OUT / f"tiny-{name}.json"
        path.write_text(json.dumps(record(name, build), separators=(",", ":")), encoding="utf-8")
        print(f"{path.name}: {path.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
