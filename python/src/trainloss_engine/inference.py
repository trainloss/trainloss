"""Inference traces: what happens inside a model for one piece of text.

A trace runs the model once with hooks on each layer and returns:

- the norm of the residual stream at every layer and position, and how much each layer
  changed it;
- per attention head, how spread out its attention is and how much of it goes to the
  previous token and to the first token;
- a logit lens: the token each layer would predict if the model stopped there, found by
  applying the final norm and the output embedding to that layer's residual stream.

A trace can ablate the model: skip whole layers (each passes its input through) and
switch off attention heads (their share of the output projection's input is zeroed). It
can also run an edited configuration with fresh, untrained weights, keeping the
checkpoint's tokenizer.

torch and transformers are imported on the first call, so the engine stays small until a
trace is requested. One model stays loaded until another is traced or `inference.unload`
is called.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

from .rpc import INVALID_PARAMS, EngineError, MissingDependency, method

MAX_TOKENS = 128
LENS_TOP = 5
NEXT_TOP = 10
REQUIRED = ("numpy", "torch", "transformers")

# Where common architectures keep the norm applied before the output embedding.
FINAL_NORMS = (
    "model.norm",
    "transformer.ln_f",
    "gpt_neox.final_layer_norm",
    "model.decoder.final_layer_norm",
    "model.final_layernorm",
)
# OPT-350m projects the hidden state down before the output embedding.
OUTPUT_PROJECTIONS = ("model.decoder.project_out",)


@dataclass
class Loaded:
    key: tuple[str, ...]
    model: Any
    tokenizer: Any
    device: str
    layers: Any
    heads: int
    causal: bool
    dtype: str


@dataclass
class LastTrace:
    id: int
    attention: Any  # float32 tensor [layers, heads, tokens, tokens] on the CPU


_lock = threading.Lock()
_loaded: Loaded | None = None
_last: LastTrace | None = None
_trace_count = 0


def _require() -> None:
    absent = [name for name in REQUIRED if importlib.util.find_spec(name) is None]
    if absent:
        raise MissingDependency(absent, "The Inference view")


def _attribute(root: Any, path: str) -> Any:
    current = root
    for part in path.split("."):
        current = getattr(current, part, None)
        if current is None:
            return None
    return current


def find_layers(model: Any, count: int) -> Any:
    """The module list that holds the transformer blocks."""
    import torch

    for module in model.modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) == count:
            return module
    raise EngineError("Could not find the model's layers")


def lens_head(model: Any) -> Any:
    """Maps a residual stream state to logits the way the model's last layer does."""
    head = model.get_output_embeddings()
    if head is None:
        return None
    norm = next((m for m in (_attribute(model, p) for p in FINAL_NORMS) if m is not None), None)
    project = next(
        (m for m in (_attribute(model, p) for p in OUTPUT_PROJECTIONS) if m is not None), None
    )

    def apply(hidden: Any) -> Any:
        if norm is not None:
            hidden = norm(hidden)
        if project is not None:
            hidden = project(hidden)
        return head(hidden)

    return apply


def stored_dtype(config: Any) -> str | None:
    """The dtype the checkpoint was saved in, from its config, as a torch name."""
    value = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    if value is None:
        return None
    return str(value).removeprefix("torch.")


def run_dtype(stored: str | None, device: str) -> str:
    """The dtype to run in: the stored one where the device handles it, else float32.

    Running in the stored dtype matches the published model and, for 16-bit
    checkpoints, halves the memory. CPUs run bfloat16 but not float16 well.
    """
    if stored == "bfloat16" or (stored == "float16" and device == "cuda"):
        return stored
    return "float32"


# Where each family keeps the projection that mixes attention heads back together.
ATTENTION_OUTPUTS = (
    "o_proj",
    "out_proj",
    "attn.c_proj",
    "attention.dense",
    "attention.output.dense",
)


def attention_output(layer: Any) -> Any:
    """The module whose input holds each attention head's output side by side."""
    for name, module in layer.named_modules():
        named = any(name == path or name.endswith(f".{path}") for path in ATTENTION_OUTPUTS)
        if named and "mlp" not in name:
            return module
    raise EngineError("Could not find the attention output projection")


def _ablation_hooks(loaded: Loaded, ablate: dict[str, Any] | None) -> list[Any]:
    """Hooks that skip layers and silence heads for one forward pass."""
    if not ablate:
        return []
    handles: list[Any] = []
    count = len(loaded.layers)
    skip = {int(index) for index in ablate.get("skip", [])}
    for index in skip:
        if not 0 <= index < count:
            raise EngineError(f"There is no layer {index}", INVALID_PARAMS)
        layer = loaded.layers[index]
        held: dict[str, Any] = {}

        def remember(
            _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], held: dict[str, Any] = held
        ) -> None:
            held["input"] = args[0] if args else kwargs["hidden_states"]

        def replace(
            _module: Any, _args: Any, _kwargs: Any, output: Any, held: dict[str, Any] = held
        ) -> Any:
            if isinstance(output, (tuple, list)):
                return type(output)([held["input"], *output[1:]])
            return held["input"]

        handles.append(layer.register_forward_pre_hook(remember, with_kwargs=True))
        handles.append(layer.register_forward_hook(replace, with_kwargs=True))
    for key, heads in (ablate.get("heads") or {}).items():
        index = int(key)
        if not 0 <= index < count:
            raise EngineError(f"There is no layer {index}", INVALID_PARAMS)
        projection = attention_output(loaded.layers[index])
        silenced = [int(head) for head in heads]
        if any(not 0 <= head < loaded.heads for head in silenced):
            raise EngineError(f"Layer {index} has {loaded.heads} heads", INVALID_PARAMS)

        def zero(
            _module: Any, args: tuple[Any, ...], silenced: list[int] = silenced
        ) -> tuple[Any, ...]:
            values = args[0].clone()
            size = values.shape[-1] // loaded.heads
            for head in silenced:
                values[..., head * size : (head + 1) * size] = 0
            return (values, *args[1:])

        handles.append(projection.register_forward_pre_hook(zero))
    return handles


def _source_args(source: dict[str, Any]) -> tuple[tuple[str, ...], str, dict[str, Any]]:
    kind = source.get("kind")
    if kind == "local" and isinstance(source.get("path"), str):
        return ("local", source["path"]), source["path"], {"local_files_only": True}
    if kind == "hub" and isinstance(source.get("repo"), str):
        revision = str(source.get("revision") or "main")
        token = os.environ.get("HF_TOKEN") or None
        return (
            ("hub", source["repo"], revision),
            source["repo"],
            {"revision": revision, "token": token},
        )
    raise EngineError("Unknown model source", INVALID_PARAMS)


def _unload_locked() -> None:
    global _loaded, _last
    if _loaded is None:
        return
    device = _loaded.device
    _loaded = None
    _last = None
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def _load(source: dict[str, Any], edited: dict[str, Any] | None = None) -> Loaded:
    global _loaded
    key, reference, options = _source_args(source)
    if edited:
        key = (*key, "config", json.dumps(edited, sort_keys=True))
    if _loaded is not None and _loaded.key == key:
        return _loaded
    _unload_locked()

    import torch

    # transformers 4.x also imports TensorFlow and Flax when they are installed, which
    # costs seconds and memory the trace does not need.
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    import transformers

    config = transformers.AutoConfig.from_pretrained(reference, **options)
    architectures = getattr(config, "architectures", None) or []
    causal = any(name.endswith(("ForCausalLM", "LMHeadModel")) for name in architectures)
    model_class = transformers.AutoModelForCausalLM if causal else transformers.AutoModel
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if edited:
        # An edited architecture has no trained weights: start from a fresh model.
        for name, value in edited.items():
            if name != "model_type":
                setattr(config, name, value)
        config.architectures = architectures
        dtype = "float32"
        torch.manual_seed(0)
        model = model_class.from_config(config, attn_implementation="eager")  # type: ignore[no-untyped-call]
    else:
        dtype = run_dtype(stored_dtype(config), device)
        # Eager attention is the implementation that can return attention weights.
        model = model_class.from_pretrained(
            reference, dtype=getattr(torch, dtype), attn_implementation="eager", **options
        )
    model.to(device).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(reference, **options)
    layers = find_layers(model, config.num_hidden_layers)
    _loaded = Loaded(
        key=key,
        model=model,
        tokenizer=tokenizer,
        device=device,
        layers=layers,
        heads=config.num_attention_heads,
        causal=causal,
        dtype=dtype,
    )
    return _loaded


def _capture(
    loaded: Loaded, input_ids: Any, ablate: dict[str, Any] | None = None
) -> tuple[Any, Any, Any]:
    """Runs the model and returns residual states, attention weights and logits."""
    import torch

    states: list[Any] = [None] * (len(loaded.layers) + 1)

    def before_first(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        states[0] = args[0] if args else kwargs["hidden_states"]

    def after(index: int) -> Any:
        def hook(_module: Any, _args: Any, output: Any) -> None:
            # Most blocks return a tuple; GPT-1's returns a list.
            states[index + 1] = output[0] if isinstance(output, (tuple, list)) else output

        return hook

    # Ablation hooks go first, so the recorded states show their effect.
    handles = _ablation_hooks(loaded, ablate)
    handles.append(loaded.layers[0].register_forward_pre_hook(before_first, with_kwargs=True))
    handles += [layer.register_forward_hook(after(i)) for i, layer in enumerate(loaded.layers)]
    try:
        with torch.inference_mode():
            outputs = loaded.model(input_ids=input_ids, output_attentions=True)
    finally:
        for handle in handles:
            handle.remove()
    if any(state is None for state in states) or not outputs.attentions:
        raise EngineError("The model did not report its layer outputs")
    # States keep the model's dtype so the lens runs them through the same weights.
    residual = torch.stack([state[0] for state in states])
    attention = torch.stack([weights[0].float() for weights in outputs.attentions])
    logits = outputs.logits[0].float() if loaded.causal else None
    return residual, attention, logits


def head_statistics(attention: Any) -> dict[str, Any]:
    """Per layer and head: spread, previous-token share and first-token share.

    Spread is the entropy of a query's attention divided by the largest entropy it could
    have, so 0 means one key gets everything and 1 means every key gets the same share.
    Each is averaged over queries from the second token on, since the first query sees
    only itself.
    """
    import torch

    layers, heads, count, _ = attention.shape
    if count < 2:
        zeros = torch.zeros((layers, heads))
        return {"spread": zeros, "previous": zeros, "first": zeros}
    queries = torch.arange(1, count)
    rows = attention[:, :, 1:, :]
    entropy = -(rows * torch.log(rows.clamp_min(1e-12))).sum(-1)
    # A causal query at position i sees i + 1 keys; a bidirectional one sees all of them.
    causal = bool(torch.all(attention[..., 0, 1:] == 0))
    visible = (queries + 1).float() if causal else torch.full((count - 1,), float(count))
    spread = (entropy / torch.log(visible)).mean(-1)
    previous = attention[:, :, queries, queries - 1].mean(-1)
    first = attention[:, :, 1:, 0].mean(-1)
    return {"spread": spread, "previous": previous, "first": first}


@method("inference.trace")
def trace(
    source: dict[str, Any],
    text: str,
    ablate: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _require()
    import torch

    from .weights import encode

    global _last, _trace_count
    started = time.perf_counter()
    with _lock:
        loaded = _load(source, config)
        tokenizer = loaded.tokenizer
        all_ids: list[int] = tokenizer(text)["input_ids"]
        if not all_ids:
            raise EngineError("The text has no tokens", INVALID_PARAMS)
        ids = all_ids[:MAX_TOKENS]
        vocab = loaded.model.get_input_embeddings().num_embeddings
        if max(ids) >= vocab:
            raise EngineError(
                f"The tokenizer makes token {max(ids)}, but the edited model has {vocab} tokens",
                INVALID_PARAMS,
            )
        input_ids = torch.tensor([ids], device=loaded.device)
        residual, attention, logits = _capture(loaded, input_ids, ablate)

        def text_of(token_id: int) -> str:
            decoded: str = tokenizer.decode([token_id], skip_special_tokens=False)
            return decoded

        texts: dict[int, str] = {token_id: text_of(token_id) for token_id in ids}
        lens: dict[str, Any] | None = None
        predictions: list[dict[str, Any]] | None = None
        head = lens_head(loaded.model) if loaded.causal else None
        if head is not None and logits is not None:
            top_ids = []
            top_probs = []
            last_top = []
            with torch.inference_mode():
                for state in residual:
                    probs = head(state).float().softmax(-1)
                    best, index = probs.max(-1)
                    top_ids.append(index)
                    top_probs.append(best)
                    values, indices = probs[-1].topk(LENS_TOP)
                    last_top.append(list(zip(indices.tolist(), values.tolist(), strict=True)))
                final = logits[-1].softmax(-1)
                values, indices = final.topk(NEXT_TOP)
            id_grid = torch.stack(top_ids).cpu()
            for token_id in id_grid.flatten().tolist():
                texts.setdefault(token_id, "")
            for entries in last_top:
                for token_id, _ in entries:
                    texts.setdefault(token_id, "")
            predictions = [
                {"id": token_id, "prob": prob}
                for token_id, prob in zip(indices.tolist(), values.tolist(), strict=True)
            ]
            for entry in predictions:
                texts.setdefault(entry["id"], "")
            lens = {
                "ids": id_grid.flatten().tolist(),
                "probs": encode(torch.stack(top_probs).cpu().numpy()),
                "last": [[{"id": i, "prob": p} for i, p in entries] for entries in last_top],
            }
        for token_id, value in texts.items():
            if not value:
                texts[token_id] = text_of(token_id)

        stats = head_statistics(attention.cpu())
        states = residual.float()
        norms = states.norm(dim=-1)
        updates = (states[1:] - states[:-1]).norm(dim=-1)
        _trace_count += 1
        _last = LastTrace(id=_trace_count, attention=attention.cpu())
        return {
            "id": _trace_count,
            "device": loaded.device,
            "dtype": loaded.dtype,
            "tokens": [{"id": token_id, "text": texts[token_id]} for token_id in ids],
            "truncated": len(all_ids) > MAX_TOKENS,
            "layerCount": len(loaded.layers),
            "headCount": loaded.heads,
            "residualNorms": encode(norms.cpu().numpy()),
            "updateNorms": encode(updates.cpu().numpy()),
            "heads": {name: encode(value.numpy()) for name, value in stats.items()},
            "lens": lens,
            "next": predictions,
            "texts": {str(token_id): value for token_id, value in texts.items()},
            "elapsedMs": round((time.perf_counter() - started) * 1000),
            "untrained": bool(config),
        }


@method("inference.attention")
def attention(trace: int, layer: int, head: int) -> dict[str, Any]:
    """The attention weights of one head from the latest trace, queries by keys."""
    from .weights import encode

    with _lock:
        last = _last
    if last is None or last.id != trace:
        raise EngineError("The trace is out of date. Run it again.")
    layers, heads, count, _ = last.attention.shape
    if not (0 <= layer < layers and 0 <= head < heads):
        raise EngineError("Layer or head out of range", INVALID_PARAMS)
    return {"size": count, "data": encode(last.attention[layer, head].numpy())}


@method("inference.unload")
def unload(source: dict[str, Any] | None = None) -> bool:
    """Frees the loaded model, or only if it came from `source`. Returns whether it did."""
    with _lock:
        if _loaded is None:
            return False
        if source is not None and _source_args(source)[0] != _loaded.key:
            return False
        _unload_locked()
        return True
