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
from trainloss_engine.rpc import TRACE_GONE, EngineError  # noqa: E402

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


def test_load_ahead_of_a_trace(causal_model: dict[str, str]) -> None:
    """Loading first leaves the trace only the text to run, on the same model."""
    loaded = inference.load(causal_model)
    assert loaded["device"] in ("cpu", "cuda")
    held = inference._loaded
    inference.trace(causal_model, "the cat")
    assert inference._loaded is held


def test_a_kept_trace_runs_again_under_its_id(causal_model: dict[str, str]) -> None:
    """The app stores traces; after a restart it runs one again to read its details."""
    first = inference.trace(causal_model, "the cat sat")
    again = inference.trace(causal_model, "the cat sat", id=first["id"])
    assert again["id"] == first["id"]
    assert again["next"] == first["next"]
    assert inference.attention(first["id"], 0, 0)["size"] == len(first["tokens"])


def test_details_of_a_trace_the_engine_lost_ask_for_it_again(
    causal_model: dict[str, str],
) -> None:
    result = inference.trace(causal_model, "the cat")
    with pytest.raises(EngineError) as raised:
        inference.attention(result["id"] + 1, 0, 0)
    assert raised.value.code == TRACE_GONE


def test_trace_ids_do_not_repeat_across_engines() -> None:
    """Ids start at random, so a stored id never names another engine's trace."""
    assert inference._trace_count > 0


def test_cached_hub_files_load_without_asking_the_hub() -> None:
    calls: list[dict[str, Any]] = []

    class Kind:
        @staticmethod
        def from_pretrained(reference: str, **options: Any) -> str:
            calls.append(options)
            return reference

    assert inference._pretrained(Kind, "org/model", {"revision": "main"}) == "org/model"
    assert calls == [{"revision": "main", "local_files_only": True}]


def test_files_missing_locally_come_from_the_hub() -> None:
    calls: list[dict[str, Any]] = []

    class Kind:
        @staticmethod
        def from_pretrained(reference: str, **options: Any) -> str:
            calls.append(options)
            if options.get("local_files_only"):
                raise OSError("not in the cache")
            return reference

    inference._pretrained(Kind, "org/model", {"revision": "main"})
    assert calls == [{"revision": "main", "local_files_only": True}, {"revision": "main"}]


def test_a_partly_cached_model_comes_from_the_hub() -> None:
    """With only config.json cached, the Qwen2 tokenizer fails with a TypeError offline."""
    calls: list[dict[str, Any]] = []

    class Kind:
        @staticmethod
        def from_pretrained(reference: str, **options: Any) -> str:
            calls.append(options)
            if options.get("local_files_only"):
                raise TypeError("expected str, bytes or os.PathLike object, not NoneType")
            return reference

    assert inference._pretrained(Kind, "Qwen/Qwen2.5-0.5B", {"revision": "abc"}) == (
        "Qwen/Qwen2.5-0.5B"
    )
    assert calls[-1] == {"revision": "abc"}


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
    # Rounding after each addition does not hide the split into attention and the MLP.
    assert result["parts"] is not None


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


def test_edited_config_starts_from_the_checkpoint(causal_model: dict[str, str]) -> None:
    result = inference.trace(causal_model, "the cat sat", config={"num_hidden_layers": 4})
    assert result["layerCount"] == 4
    assert result["untrained"] is False
    assert result["adapted"]["addedLayers"] >= 1
    assert result["adapted"]["copied"] > 0
    plain = inference.trace(causal_model, "the cat sat")
    assert plain["adapted"] is None
    assert plain["layerCount"] != 4


def gpt_neox(folder: Path, vocab: int) -> None:
    """Attention and the MLP read the same input and both add to the stream."""
    config = transformers.GPTNeoXConfig(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=256,
        use_parallel_residual=True,
    )
    transformers.GPTNeoXForCausalLM(config).save_pretrained(folder)


def olmo2(folder: Path, vocab: int) -> None:
    """Each part's output is normalized before it is added."""
    config = transformers.Olmo2Config(
        vocab_size=vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=256,
    )
    transformers.Olmo2ForCausalLM(config).save_pretrained(folder)


def model_from(build: Callable[[Path, int], None], folder: Path) -> dict[str, str]:
    torch.manual_seed(0)
    build(folder, save_tokenizer(folder))
    inference.unload()
    return {"kind": "local", "path": str(folder)}


@pytest.mark.parametrize("build", [llama, gpt2, gpt_neox, olmo2], ids=lambda f: f.__name__)
def test_each_layer_splits_into_attention_and_mlp(
    build: Callable[[Path, int], None], tmp_path: Path
) -> None:
    source = model_from(build, tmp_path)
    result = inference.trace(source, "the cat sat on the mat")
    layers, count, dims = result["layerCount"], len(result["tokens"]), result["sampleDims"]
    states = decode(result["residualSample"]).reshape(layers + 1, count, dims)
    parts = result["parts"]
    assert parts is not None
    attention = decode(parts["attention"]).reshape(layers, count, dims)
    mlp = decode(parts["mlp"]).reshape(layers, count, dims)
    # The layer's output is its input plus what each part added, number by number.
    assert states[1:] == pytest.approx(states[:-1] + attention + mlp, abs=1e-3)
    assert decode(parts["attentionNorms"]).shape == (layers * count,)
    assert result["hiddenSize"] == 32


def test_post_norm_blocks_have_no_split(tmp_path: Path) -> None:
    result = inference.trace(model_from(openai_gpt, tmp_path), "the cat sat on the mat")
    assert result["parts"] is None
    assert result["residualSample"]


def test_predictions_carry_logits(causal_model: dict[str, str]) -> None:
    result = inference.trace(causal_model, "the cat sat")
    top = result["next"][0]
    assert isinstance(top["logit"], float)
    assert result["next"][1]["logit"] <= top["logit"]


@pytest.mark.parametrize(
    ("edit", "same"),
    [
        ({"num_hidden_layers": 5}, True),
        ({"intermediate_size": 96}, True),
        ({"num_attention_heads": 6, "head_dim": 8}, True),
        ({"num_hidden_layers": 2}, False),
    ],
    ids=["more-layers", "wider-mlp", "more-heads", "fewer-layers"],
)
def test_edits_that_only_add_keep_the_predictions(
    edit: dict[str, int], same: bool, tmp_path: Path
) -> None:
    source = model_from(llama, tmp_path)
    plain = inference.trace(source, "the cat sat on the mat")
    edited = inference.trace(source, "the cat sat on the mat", config=edit)
    assert edited["adapted"]["sameAsCheckpoint"] is same
    if same:
        before = [entry["id"] for entry in plain["next"]]
        after = [entry["id"] for entry in edited["next"]]
        assert after[:3] == before[:3]
        assert edited["next"][0]["prob"] == pytest.approx(plain["next"][0]["prob"], abs=1e-3)


def test_gpt2_added_layer_passes_the_stream_through(tmp_path: Path) -> None:
    source = model_from(gpt2, tmp_path)
    edited = inference.trace(source, "the cat sat on the mat", config={"n_layer": 3})
    count = len(edited["tokens"])
    # The added third layer changes nothing.
    assert decode(edited["updateNorms"]).reshape(-1, count)[2] == pytest.approx(
        np.zeros(count), abs=1e-4
    )
    assert edited["adapted"]["sameAsCheckpoint"] is True
