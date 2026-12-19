"""The per-token records must add up: every number they hold follows from the others by
the arithmetic the app writes out, for each family of model the app ships."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
np = pytest.importorskip("numpy")

from test_inference import (  # noqa: E402
    bert,
    decode,
    gpt2,
    gpt_neox,
    llama,
    olmo2,
    openai_gpt,
    save_tokenizer,
)

from trainloss_engine import inference, inference_detail  # noqa: E402
from trainloss_engine.rpc import EngineError  # noqa: E402

TEXT = "the cat sat on the mat"


def qwen3(folder: Path, vocab: int) -> None:
    """Query and key norms on each head, before the rotation."""
    config = transformers.Qwen3Config(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
    )
    transformers.Qwen3ForCausalLM(config).save_pretrained(folder)


def gpt_neo(folder: Path, vocab: int) -> None:
    config = transformers.GPTNeoConfig(
        vocab_size=vocab,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        attention_types=[[["global", "local"], 1]],
        max_position_embeddings=256,
    )
    transformers.GPTNeoForCausalLM(config).save_pretrained(folder)


def opt(folder: Path, vocab: int) -> None:
    config = transformers.OPTConfig(
        vocab_size=vocab,
        hidden_size=32,
        ffn_dim=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=256,
        word_embed_proj_dim=32,
    )
    transformers.OPTForCausalLM(config).save_pretrained(folder)


def opt_post(folder: Path, vocab: int) -> None:
    """OPT-350m: norms after each addition, and projections around the stream."""
    config = transformers.OPTConfig(
        vocab_size=vocab,
        hidden_size=32,
        ffn_dim=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=256,
        word_embed_proj_dim=16,
        do_layer_norm_before=False,
    )
    transformers.OPTForCausalLM(config).save_pretrained(folder)


FAMILIES = [llama, qwen3, olmo2, gpt2, openai_gpt, gpt_neo, opt, opt_post, gpt_neox, bert]


def load(build: Callable[[Path, int], None], folder: Path) -> dict[str, str]:
    torch.manual_seed(0)
    build(folder, save_tokenizer(folder))
    inference.unload()
    return {"kind": "local", "path": str(folder)}


def vec(record: dict[str, Any], key: str) -> Any:
    return decode(record[key]).astype(np.float64)


def row(trace: int, layer: int, matrix: str, index: int, axis: str = "row") -> tuple[Any, float]:
    result = inference_detail.weights_detail(trace, layer, matrix, index, axis)
    return decode(result["values"]).astype(np.float64), result["bias"] or 0.0


def close(a: Any, b: Any) -> None:
    assert np.asarray(a) == pytest.approx(np.asarray(b), abs=2e-4, rel=2e-3)


@pytest.mark.parametrize("build", FAMILIES, ids=lambda f: f.__name__)
def test_layer_records_add_up(build: Callable[[Path, int], None], tmp_path: Path) -> None:
    trace = inference.trace(load(build, tmp_path), TEXT)
    count = len(trace["tokens"])
    for layer in range(trace["layerCount"]):
        for position in (0, count - 1):
            record = inference_detail.layer_detail(trace["id"], layer, position)
            assert record["matches"], (layer, position)
            attention = record["attention"]
            assert attention["matches"]
            assert record["mlp"]["matches"]
            assert all(norm["matches"] for norm in record["norms"].values())
            if attention["rotary"]:
                assert attention["rotary"]["matches"]
            heads, head_dim = attention["heads"], attention["headDim"]
            keys = attention["keys"]
            inputs = vec(attention, "inputs").reshape(keys, -1)
            own = position if keys > position else 0
            # Each query, key and value number is one row of weights times the input.
            q = vec(attention, "q")
            k = vec(attention, "k").reshape(keys, -1)
            for index in (0, heads * head_dim - 1):
                weights, bias = row(trace["id"], layer, "q", index)
                close(inputs[position] @ weights + bias, q[index])
            for index in (0, k.shape[1] - 1):
                weights, bias = row(trace["id"], layer, "k", index)
                close(inputs[0] @ weights + bias, k[0, index])
                weights, bias = row(trace["id"], layer, "v", index)
                close(
                    inputs[keys - 1] @ weights + bias,
                    vec(attention, "v").reshape(keys, -1)[-1, index],
                )
            # The output projection reads the heads' mixed values.
            mixed = vec(attention, "mixed")
            out = vec(attention, "output")
            for index in (0, out.size - 1):
                weights, bias = row(trace["id"], layer, "o", index)
                close(mixed @ weights + bias, out[index])
            # Scores are q·k times the scale; their softmax gives the shares.
            q_dot = vec(attention, "qDot")
            k_dot = vec(attention, "kDot").reshape(keys, -1)
            scores = vec(attention, "scores").reshape(heads, keys)
            group = heads // attention["kvHeads"]
            g = (heads - 1) // group
            close(
                k_dot[own, g * head_dim : (g + 1) * head_dim]
                @ q_dot[(heads - 1) * head_dim :]
                * attention["scale"],
                scores[heads - 1, own],
            )
            # The MLP: rows of its matrices times what it reads.
            mlp = record["mlp"]
            mlp_in = vec(mlp, "input")
            up = vec(mlp, "up")
            weights, bias = row(trace["id"], layer, "up", up.size - 1)
            close(mlp_in @ weights + bias, up[-1])
            hidden = vec(mlp, "product") if mlp["gated"] else vec(mlp, "act")
            output = vec(mlp, "output")
            weights, bias = row(trace["id"], layer, "down", 0)
            close(hidden @ weights + bias, output[0])
            column, _ = row(trace["id"], layer, "down", 0, "column")
            assert column.size == output.size


@pytest.mark.parametrize("build", FAMILIES, ids=lambda f: f.__name__)
def test_the_two_ends_add_up(build: Callable[[Path, int], None], tmp_path: Path) -> None:
    trace = inference.trace(load(build, tmp_path), TEXT)
    count = len(trace["tokens"])
    for position in (0, count - 1):
        record = inference_detail.embedding_detail(trace["id"], position)
        assert record["matches"]
        token = record["parts"][0]
        assert token["name"] == "token" and token["index"] == trace["tokens"][position]["id"]
        values, _ = row(trace["id"], -1, "embed", token["index"])
        close(values, decode(token["row"]))
    if build is bert:
        with pytest.raises(EngineError, match="next token"):
            inference_detail.output_detail(trace["id"])
        return
    output = inference_detail.output_detail(trace["id"])
    assert output["matches"]
    assert output["ids"][0] == trace["next"][0]["id"]
    vector = vec(output, "vector")
    weights, bias = row(trace["id"], -1, "unembed", output["ids"][0])
    close(vector @ weights + bias, output["logits"][0])
    # The probability is e to the score over the sum of e to every score.
    assert np.exp(output["logits"][0] - output["logTotal"]) == pytest.approx(
        trace["next"][0]["prob"], rel=1e-3
    )


def test_ablated_layers_and_heads(tmp_path: Path) -> None:
    source = load(llama, tmp_path)
    trace = inference.trace(source, TEXT, ablate={"skip": [0], "heads": {"1": [2]}})
    skipped = inference_detail.layer_detail(trace["id"], 0, 2)
    assert skipped["skipped"] is True
    assert decode(skipped["input"]) == pytest.approx(decode(skipped["output"]))
    record = inference_detail.layer_detail(trace["id"], 1, 2)
    assert record["attention"]["silenced"] == [2]
    head_dim = record["attention"]["headDim"]
    assert np.allclose(decode(record["attention"]["mixed"])[2 * head_dim : 3 * head_dim], 0)
    assert record["matches"]


def test_stale_and_out_of_range_requests(tmp_path: Path) -> None:
    trace = inference.trace(load(llama, tmp_path), TEXT)
    with pytest.raises(EngineError, match="out of date"):
        inference_detail.layer_detail(trace["id"] - 1, 0, 0)
    with pytest.raises(EngineError, match="no layer"):
        inference_detail.layer_detail(trace["id"], 9, 0)
    with pytest.raises(EngineError, match="no token"):
        inference_detail.layer_detail(trace["id"], 0, 99)
    with pytest.raises(EngineError, match="Unknown matrix"):
        inference_detail.weights_detail(trace["id"], 0, "nope", 0)
