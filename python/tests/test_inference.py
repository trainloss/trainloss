from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
np = pytest.importorskip("numpy")

from trainloss_engine import inference  # noqa: E402
from trainloss_engine.rpc import EngineError  # noqa: E402

CORPUS = ["the cat sat on the mat", "the hat is on the cat", "that cat"] * 20


def decode(data: str) -> Any:
    return np.frombuffer(base64.b64decode(data), dtype="<f4")


def save_tokenizer(folder: Path) -> int:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    bpe = Tokenizer(models.BPE())
    bpe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<s>", "[CLS]", "[SEP]", "[MASK]", "[PAD]"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    bpe.train_from_iterator(CORPUS, trainer)
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=bpe, bos_token="<s>")
    fast.save_pretrained(folder)
    return int(bpe.get_vocab_size())


def llama(folder: Path, vocab: int) -> None:
    config = transformers.LlamaConfig(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    transformers.LlamaForCausalLM(config).save_pretrained(folder)


def gpt2(folder: Path, vocab: int) -> None:
    config = transformers.GPT2Config(
        vocab_size=vocab, n_embd=32, n_layer=2, n_head=4, n_positions=256
    )
    transformers.GPT2LMHeadModel(config).save_pretrained(folder)


def openai_gpt(folder: Path, vocab: int) -> None:
    """GPT-1: layer norm after each residual add and no final norm."""
    config = transformers.OpenAIGPTConfig(
        vocab_size=vocab, n_embd=32, n_layer=2, n_head=4, n_positions=256
    )
    transformers.OpenAIGPTLMHeadModel(config).save_pretrained(folder)


def bert(folder: Path, vocab: int) -> None:
    config = transformers.BertConfig(
        vocab_size=vocab,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=256,
    )
    transformers.BertForMaskedLM(config).save_pretrained(folder)


@pytest.fixture(params=[llama, gpt2, openai_gpt], ids=["llama", "gpt2", "openai-gpt"])
def causal_model(request: pytest.FixtureRequest, tmp_path: Path) -> dict[str, str]:
    torch.manual_seed(0)
    build: Callable[[Path, int], None] = request.param
    build(tmp_path, save_tokenizer(tmp_path))
    inference.unload()
    return {"kind": "local", "path": str(tmp_path)}


def floats(result: dict[str, Any], key: str) -> Any:
    return decode(result[key])


def test_trace_shapes(causal_model: dict[str, str]) -> None:
    result = inference.trace(causal_model, "the cat sat on the mat")
    layers, heads, count = result["layerCount"], result["headCount"], len(result["tokens"])
    assert floats(result, "residualNorms").shape == ((layers + 1) * count,)
    assert floats(result, "updateNorms").shape == (layers * count,)
    for name in ("spread", "previous", "first"):
        values = decode(result["heads"][name])
        assert values.shape == (layers * heads,)
        assert np.all(values >= -1e-6) and np.all(values <= 1 + 1e-5)
    assert len(result["lens"]["ids"]) == (layers + 1) * count
    assert all(str(entry["id"]) in result["texts"] for entry in result["next"])


def test_lens_on_the_last_layer_matches_the_model(causal_model: dict[str, str]) -> None:
    """The final norm and output embedding applied to the last layer give the logits."""
    result = inference.trace(causal_model, "the cat sat")
    last_layer = result["lens"]["last"][-1]
    assert [entry["id"] for entry in last_layer] == [entry["id"] for entry in result["next"][:5]]
    for lens_entry, model_entry in zip(last_layer, result["next"], strict=False):
        assert lens_entry["prob"] == pytest.approx(model_entry["prob"], rel=1e-4)


def test_attention_rows(causal_model: dict[str, str]) -> None:
    result = inference.trace(causal_model, "the cat sat on the mat")
    weights = inference.attention(result["id"], 1, 2)
    size = weights["size"]
    matrix = decode(weights["data"]).reshape(size, size)
    assert matrix.sum(axis=1) == pytest.approx(np.ones(size), abs=1e-5)
    assert np.allclose(np.triu(matrix, k=1), 0)
    with pytest.raises(EngineError, match="out of date"):
        inference.attention(result["id"] - 1, 0, 0)
    with pytest.raises(EngineError, match="out of range"):
        inference.attention(result["id"], 0, 99)


def test_long_text_is_truncated(causal_model: dict[str, str]) -> None:
    result = inference.trace(causal_model, "the cat sat on the mat " * 60)
    assert result["truncated"] is True
    assert len(result["tokens"]) == inference.MAX_TOKENS


def test_encoder_models_skip_the_lens(tmp_path: Path) -> None:
    torch.manual_seed(0)
    bert(tmp_path, save_tokenizer(tmp_path))
    inference.unload()
    result = inference.trace({"kind": "local", "path": str(tmp_path)}, "the cat sat")
    assert result["lens"] is None and result["next"] is None
    assert decode(result["heads"]["spread"]).shape == (2 * 4,)


def test_head_statistics_on_known_patterns() -> None:
    count = 6
    previous = torch.zeros(count, count)
    previous[0, 0] = 1
    for query in range(1, count):
        previous[query, query - 1] = 1
    uniform = torch.tril(torch.ones(count, count))
    uniform = uniform / uniform.sum(-1, keepdim=True)
    stats = inference.head_statistics(torch.stack([previous, uniform]).unsqueeze(0))
    # Query q spreads evenly over q + 1 keys, so the previous token gets 1 / (q + 1).
    uniform_previous = sum(1 / (query + 1) for query in range(1, count)) / (count - 1)
    assert stats["previous"][0].tolist() == pytest.approx([1.0, uniform_previous])
    assert stats["spread"][0].tolist() == pytest.approx([0.0, 1.0], abs=1e-6)
    assert stats["first"][0, 0].item() == pytest.approx(1 / (count - 1))


def test_run_dtype_keeps_16_bit_checkpoints_where_supported() -> None:
    assert inference.run_dtype("bfloat16", "cpu") == "bfloat16"
    assert inference.run_dtype("float16", "cpu") == "float32"
    assert inference.run_dtype("float16", "cuda") == "float16"
    assert inference.run_dtype(None, "cuda") == "float32"
    config = transformers.LlamaConfig(dtype="bfloat16")
    assert inference.stored_dtype(config) == "bfloat16"


def test_bfloat16_models_trace(tmp_path: Path) -> None:
    torch.manual_seed(0)
    vocab = save_tokenizer(tmp_path)
    llama(tmp_path, vocab)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config["dtype"] = config["torch_dtype"] = "bfloat16"
    config_path.write_text(json.dumps(config))
    inference.unload()
    result = inference.trace({"kind": "local", "path": str(tmp_path)}, "the cat sat")
    assert result["dtype"] == "bfloat16"
    last_layer = result["lens"]["last"][-1]
    assert [entry["id"] for entry in last_layer] == [entry["id"] for entry in result["next"][:5]]


def test_unload_only_the_named_model(causal_model: dict[str, str], tmp_path: Path) -> None:
    inference.trace(causal_model, "the cat")
    assert inference.unload({"kind": "local", "path": str(tmp_path / "other")}) is False
    assert inference.unload(causal_model) is True
    assert inference.unload(causal_model) is False


def test_skipped_layer_passes_its_input_through(causal_model: dict[str, str]) -> None:
    plain = inference.trace(causal_model, "the cat sat on the mat")
    skipped = inference.trace(causal_model, "the cat sat on the mat", ablate={"skip": [1]})
    count = len(plain["tokens"])
    # Layer 1 changes nothing, so the state after it equals the state after layer 0.
    # (Norms alone cannot show it: GPT-1 normalizes after every layer.)
    assert floats(skipped, "updateNorms").reshape(-1, count)[1] == pytest.approx(
        np.zeros(count), abs=1e-4
    )
    assert floats(plain, "updateNorms").reshape(-1, count)[1].min() > 1e-3


def test_silenced_heads_change_the_output(causal_model: dict[str, str]) -> None:
    plain = inference.trace(causal_model, "the cat sat on the mat")
    silenced = inference.trace(
        causal_model, "the cat sat on the mat", ablate={"heads": {"0": [0, 1, 2, 3]}}
    )
    # Compare predictions: in GPT-1 every layer ends in a norm, so state norms barely move.
    before = {entry["id"]: entry["prob"] for entry in plain["next"]}
    after = {entry["id"]: entry["prob"] for entry in silenced["next"]}
    shared = set(before) & set(after)
    assert set(before) != set(after) or any(abs(before[key] - after[key]) > 1e-6 for key in shared)
    with pytest.raises(EngineError, match="heads"):
        inference.trace(causal_model, "the cat", ablate={"heads": {"0": [99]}})


def test_edited_config_runs_untrained(causal_model: dict[str, str]) -> None:
    layers_key = "num_hidden_layers"
    result = inference.trace(causal_model, "the cat sat", config={layers_key: 4})
    assert result["layerCount"] == 4
    assert result["untrained"] is True
    plain = inference.trace(causal_model, "the cat sat")
    assert plain["untrained"] is False
    assert plain["layerCount"] != 4
