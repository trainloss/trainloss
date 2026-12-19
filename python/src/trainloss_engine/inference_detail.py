"""The arithmetic inside a traced model, one token at a time.

`inference.layer` runs the latest trace's text again and records every vector one layer
works with for one token: what it reads, its norms, each head's query, keys and values,
the scores and shares, what the heads pass on, the MLP's hidden units and what the layer
writes back to the stream. `inference.embedding` and `inference.output` do the same for
the two ends of the model, and `inference.weights` returns one row or column of a weight
matrix, so a single number's weighted sum can be written out in full.

Every record is checked against the model. A recomputation from the recorded numbers
that does not give what the model computed is reported as such, never shown as if it
matched.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from typing import Any

from . import inference as base
from .rpc import INVALID_PARAMS, TRACE_GONE, EngineError, method

# Details kept per trace, so stepping back and forth does not run the model again.
CACHE_SIZE = 48
# How far a recomputation may differ from the model, relative to the values' size. 16-bit
# models round every intermediate, so they get more room.
TOLERANCE = {"float32": 2e-3, "float16": 3e-2, "bfloat16": 6e-2}
TOP_OUTPUTS = 10
# The function most families call for attention, which a record wraps to see its inputs.
EAGER = "eager_attention_forward"


@dataclass(frozen=True)
class Recipe:
    """Where one family keeps the parts of a layer, by path inside the layer."""

    style: str  # "pre", "parallel", "post" or "sandwich"
    norms: dict[str, str]  # "attention", "mlp" (before each), "attentionOut", "mlpOut"
    attention: str
    o: str
    up: str
    down: str
    q: str | None = None
    k: str | None = None
    v: str | None = None
    qkv: str | None = None
    qkv_layout: str | None = None  # "gpt2" (q | k | v) or "neox" (per head)
    q_norm: str | None = None
    k_norm: str | None = None
    qk_norm: str | None = None  # "head" or "full"
    gate: str | None = None
    act: str | None = None
    eager: bool = True
    # For attention written out in the model's own code: the factor on q·k.
    scale: float | None = None
    extra: dict[str, str] = field(default_factory=dict)


def _llama_like(layer: Any, style: str = "pre") -> Recipe:
    attention = layer.self_attn
    qk_norm = None
    if hasattr(attention, "q_norm"):
        head_dim = getattr(attention, "head_dim", None)
        size = getattr(attention.q_norm, "weight", None)
        qk_norm = "head" if size is not None and size.shape[-1] == head_dim else "full"
    norms = (
        {"attentionOut": "post_attention_layernorm", "mlpOut": "post_feedforward_layernorm"}
        if style == "sandwich"
        else {"attention": "input_layernorm", "mlp": "post_attention_layernorm"}
    )
    return Recipe(
        style=style,
        norms=norms,
        attention="self_attn",
        q="self_attn.q_proj",
        k="self_attn.k_proj",
        v="self_attn.v_proj",
        o="self_attn.o_proj",
        q_norm="self_attn.q_norm" if qk_norm else None,
        k_norm="self_attn.k_norm" if qk_norm else None,
        qk_norm=qk_norm,
        gate="mlp.gate_proj",
        up="mlp.up_proj",
        down="mlp.down_proj",
        act="mlp.act_fn",
    )


def recipe_for(loaded: base.Loaded) -> Recipe:
    config = loaded.model.config
    kind = getattr(config, "model_type", "")
    layer = loaded.layers[0]
    if kind == "olmo2":
        return _llama_like(layer, "sandwich")
    if kind == "gpt2":
        return Recipe(
            style="pre",
            norms={"attention": "ln_1", "mlp": "ln_2"},
            attention="attn",
            qkv="attn.c_attn",
            qkv_layout="gpt2",
            o="attn.c_proj",
            up="mlp.c_fc",
            down="mlp.c_proj",
        )
    if kind == "openai-gpt":
        return Recipe(
            style="post",
            norms={"attentionOut": "ln_1", "mlpOut": "ln_2"},
            attention="attn",
            qkv="attn.c_attn",
            qkv_layout="gpt2",
            o="attn.c_proj",
            up="mlp.c_fc",
            down="mlp.c_proj",
            eager=False,
            scale=None,  # set from the head size: GPT-1 divides by √d
        )
    if kind == "gpt_neo":
        return Recipe(
            style="pre",
            norms={"attention": "ln_1", "mlp": "ln_2"},
            attention="attn.attention",
            q="attn.attention.q_proj",
            k="attn.attention.k_proj",
            v="attn.attention.v_proj",
            o="attn.attention.out_proj",
            up="mlp.c_fc",
            down="mlp.c_proj",
            eager=False,
            scale=1.0,  # GPT-Neo does not scale its scores
        )
    if kind == "opt":
        before = bool(getattr(config, "do_layer_norm_before", True))
        return Recipe(
            style="pre" if before else "post",
            norms=(
                {"attention": "self_attn_layer_norm", "mlp": "final_layer_norm"}
                if before
                else {"attentionOut": "self_attn_layer_norm", "mlpOut": "final_layer_norm"}
            ),
            attention="self_attn",
            q="self_attn.q_proj",
            k="self_attn.k_proj",
            v="self_attn.v_proj",
            o="self_attn.out_proj",
            up="fc1",
            down="fc2",
        )
    if kind == "gpt_neox":
        parallel = bool(getattr(config, "use_parallel_residual", True))
        return Recipe(
            style="parallel" if parallel else "pre",
            norms={"attention": "input_layernorm", "mlp": "post_attention_layernorm"},
            attention="attention",
            qkv="attention.query_key_value",
            qkv_layout="neox",
            o="attention.dense",
            up="mlp.dense_h_to_4h",
            down="mlp.dense_4h_to_h",
        )
    if kind == "bert":
        return Recipe(
            style="post",
            norms={"attentionOut": "attention.output.LayerNorm", "mlpOut": "output.LayerNorm"},
            attention="attention.self",
            q="attention.self.query",
            k="attention.self.key",
            v="attention.self.value",
            o="attention.output.dense",
            up="intermediate.dense",
            down="output.dense",
        )
    # Llama-style layers: Llama, Mistral, Qwen2, Qwen3, SmolLM and their relatives.
    attention = getattr(layer, "self_attn", None)
    if (
        attention is not None
        and hasattr(attention, "q_proj")
        and hasattr(getattr(layer, "mlp", None), "gate_proj")
        and hasattr(layer, "input_layernorm")
    ):
        return _llama_like(layer)
    raise EngineError(f"The step-by-step view does not cover {kind or 'this kind of'} models yet")


def _module(layer: Any, path: str | None) -> Any:
    if path is None:
        return None
    found = base._attribute(layer, path)
    if found is None:
        raise EngineError(f"Could not find {path} in the layer")
    return found


def _array(tensor: Any) -> Any:
    return tensor.detach().float().cpu().numpy()


def _seq(tensor: Any) -> Any:
    """A recorded tensor as one entry per position. Some models flatten the batch of one
    away before their MLP, so a tensor may come with or without it."""
    values = _array(tensor)
    return values[0] if values.ndim >= 3 else values


def _encode(values: Any) -> str:
    from .weights import encode

    return encode(values)


def _first_arg(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if args:
        return args[0]
    for name in ("hidden_states", "input", "x"):
        if name in kwargs:
            return kwargs[name]
    return next(iter(kwargs.values()), None)


def _close(a: Any, b: Any, dtype: str) -> bool:
    import numpy as np

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False
    scale = max(1e-6, float(np.abs(b).max(initial=0.0)))
    return bool(np.abs(a - b).max(initial=0.0) <= TOLERANCE.get(dtype, 2e-3) * scale + 1e-6)


def _weight_matrix(module: Any) -> Any:
    """A module's weights as [outputs, inputs], whichever way the module stores them."""
    weight = module.weight
    if type(module).__name__ == "Conv1D":
        return weight.t()
    return weight


def _bias(module: Any) -> Any:
    bias = getattr(module, "bias", None)
    return bias if bias is not None and getattr(bias, "ndim", 0) == 1 else None


# --- Norms -----------------------------------------------------------------------------


def norm_record(module: Any, x: Any, y: Any, dtype: str) -> dict[str, Any]:
    """A norm's input, output and parameters, with whether its formula gives the output."""
    import numpy as np

    name = type(module).__name__.lower()
    kind = "rms" if "rms" in name else "layer"
    weight = getattr(module, "weight", None)
    bias = _bias(module)
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", None)
    eps = float(eps if eps is not None else 1e-5)
    w = _array(weight) if weight is not None else np.ones_like(x)
    b = _array(bias) if bias is not None else None
    x64 = x.astype(np.float64)
    if kind == "rms":
        computed = x64 / math.sqrt(float(np.mean(x64 * x64)) + eps) * w
    else:
        mean = float(np.mean(x64))
        variance = float(np.mean((x64 - mean) ** 2))
        computed = (x64 - mean) / math.sqrt(variance + eps) * w
    if b is not None:
        computed = computed + b
    return {
        "kind": kind,
        "input": _encode(x),
        "output": _encode(y),
        "weight": _encode(w) if weight is not None else None,
        "bias": _encode(b) if b is not None else None,
        "eps": eps,
        "matches": _close(computed, y, dtype),
    }


def _norm_rows(module: Any, x: Any, y: Any, dtype: str) -> dict[str, Any]:
    """Like `norm_record` for a norm applied to several vectors, one per row."""
    import numpy as np

    rows = [norm_record(module, x[i], y[i], dtype) for i in range(x.shape[0])]
    first = rows[0]
    return {
        "kind": first["kind"],
        "input": _encode(x),
        "output": _encode(y),
        "weight": first["weight"],
        "bias": first["bias"],
        "eps": first["eps"],
        "rows": int(x.shape[0]),
        "matches": all(row["matches"] for row in rows) and bool(np.isfinite(y).all()),
    }


# --- Activations -----------------------------------------------------------------------


def _activations() -> dict[str, Any]:
    import numpy as np

    def erf(values: Any) -> Any:
        return np.vectorize(math.erf)(values)

    return {
        "silu": lambda z: z / (1 + np.exp(-z)),
        "gelu": lambda z: 0.5 * z * (1 + erf(z / math.sqrt(2))),
        "gelu_tanh": lambda z: (
            0.5 * z * (1 + np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3)))
        ),
        "relu": lambda z: np.maximum(z, 0),
        "quick_gelu": lambda z: z / (1 + np.exp(-1.702 * z)),
    }


def activation_name(z: Any, y: Any, dtype: str) -> str:
    """Which activation turns z into y, from the ones the app can write out."""
    import numpy as np

    z64 = np.asarray(z, dtype=np.float64)
    for name, function in _activations().items():
        if _close(function(z64), y, dtype):
            return name
    return "other"


# --- Recording a layer -----------------------------------------------------------------


def _rotary_module(model: Any) -> Any:
    return next((m for m in model.modules() if type(m).__name__.endswith("RotaryEmbedding")), None)


def _run(
    loaded: base.Loaded,
    recipe: Recipe,
    input_ids: Any,
    ablate: dict[str, Any] | None,
    index: int,
) -> tuple[dict[str, Any], Any]:
    """Runs the model once and records the vectors of layer `index`."""
    import torch

    layer = loaded.layers[index]
    seen: dict[str, Any] = {}
    handles = base._ablation_hooks(loaded, ablate)

    def keep(name: str) -> Any:
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            value = _first_arg(args, kwargs)
            if value is not None:
                seen[f"{name}.in"] = value.detach()
            seen[f"{name}.out"] = base._first(output).detach()

        return hook

    roles: dict[str, str | None] = {
        "q": recipe.q,
        "k": recipe.k,
        "v": recipe.v,
        "qkv": recipe.qkv,
        "o": recipe.o,
        "q_norm": recipe.q_norm,
        "k_norm": recipe.k_norm,
        "gate": recipe.gate,
        "up": recipe.up,
        "down": recipe.down,
        "act": recipe.act,
    }
    for role, path in [*roles.items(), *((f"norm.{r}", p) for r, p in recipe.norms.items())]:
        module = _module(layer, path)
        if module is not None:
            handles.append(module.register_forward_hook(keep(role), with_kwargs=True))

    def layer_in(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        seen["layer.in"] = _first_arg(args, kwargs).detach()

    def layer_out(_module: Any, _args: Any, output: Any) -> None:
        seen["layer.out"] = base._first(output).detach()

    handles.append(layer.register_forward_pre_hook(layer_in, with_kwargs=True))
    handles.append(layer.register_forward_hook(layer_out))

    rotary = _rotary_module(loaded.model)
    if rotary is not None:

        def keep_rotary(_module: Any, _args: Any, output: Any) -> None:
            if isinstance(output, (tuple, list)) and len(output) == 2:
                seen["rotary"] = (output[0].detach(), output[1].detach())

        handles.append(rotary.register_forward_hook(keep_rotary))

    attention_module = _module(layer, recipe.attention)
    patched: tuple[Any, Any] | None = None
    if recipe.eager:
        namespace = sys.modules[type(attention_module).__module__]
        original = getattr(namespace, EAGER, None)
        if original is not None:

            def capture(
                module: Any,
                query: Any,
                key: Any,
                value: Any,
                attention_mask: Any,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                result = original(module, query, key, value, attention_mask, *args, **kwargs)
                if module is attention_module:
                    scaling = kwargs.get("scaling", args[0] if args else None)
                    seen["query"] = query.detach()
                    seen["key"] = key.detach()
                    seen["value"] = value.detach()
                    seen["scaling"] = scaling
                    seen["weights"] = result[1].detach()
                return result

            setattr(namespace, EAGER, capture)
            patched = (namespace, original)
    try:
        with torch.inference_mode():
            outputs = loaded.model(input_ids=input_ids, output_attentions=True)
    finally:
        for handle in handles:
            handle.remove()
        if patched is not None:
            setattr(patched[0], EAGER, patched[1])
    if "layer.in" not in seen or "layer.out" not in seen:
        raise EngineError("The model did not run the layer")
    return seen, outputs


def _split_heads(fused: Any, layout: str, heads: int) -> tuple[Any, Any, Any]:
    import numpy as np

    positions, width = fused.shape
    if layout == "gpt2":
        q, k, v = np.split(fused, 3, axis=-1)
        return q, k, v
    head_dim = width // (3 * heads)
    grouped = fused.reshape(positions, heads, 3 * head_dim)
    q = grouped[..., :head_dim].reshape(positions, -1)
    k = grouped[..., head_dim : 2 * head_dim].reshape(positions, -1)
    v = grouped[..., 2 * head_dim :].reshape(positions, -1)
    return q, k, v


def _rotate(values: Any, cos: Any, sin: Any) -> Any:
    """Rotary position embedding on the first len(cos) numbers of one head's vector."""
    import numpy as np

    size = cos.shape[-1]
    half = size // 2
    part = values[:size]
    turned = np.concatenate([-part[half:], part[:half]])
    out = values.astype(np.float64).copy()
    out[:size] = part * cos + turned * sin
    return out


def _softmax(values: Any) -> Any:
    import numpy as np

    shifted = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def record_layer(
    loaded: base.Loaded, input_ids: Any, ablate: dict[str, Any] | None, index: int, position: int
) -> dict[str, Any]:
    import numpy as np

    recipe = recipe_for(loaded)
    dtype = loaded.dtype
    seen, outputs = _run(loaded, recipe, input_ids, ablate, index)
    count = int(input_ids.shape[1])
    t = position
    h_in = _seq(seen["layer.in"])
    h_out = _seq(seen["layer.out"])
    skipped = bool(ablate and index in {int(i) for i in ablate.get("skip", [])})
    record: dict[str, Any] = {
        "layer": index,
        "position": t,
        "style": recipe.style,
        "dtype": dtype,
        "hidden": int(h_in.shape[-1]),
        "input": _encode(h_in[t]),
        "output": _encode(h_out[t]),
        "skipped": skipped,
    }
    if skipped:
        return record

    heads = loaded.heads
    keys = t + 1 if loaded.causal else count

    # Norms, by where they sit in the block.
    norms: dict[str, Any] = {}
    for role, path in recipe.norms.items():
        if f"norm.{role}.in" not in seen:
            continue
        module = _module(loaded.layers[index], path)
        x = _seq(seen[f"norm.{role}.in"])[t]
        y = _seq(seen[f"norm.{role}.out"])[t]
        norms[role] = norm_record(module, x, y, dtype)
    record["norms"] = norms

    # Queries, keys and values as the projections made them.
    if recipe.qkv:
        x_attention = _seq(seen["qkv.in"])
        q_full, k_full, v_full = _split_heads(
            _seq(seen["qkv.out"]), recipe.qkv_layout or "gpt2", heads
        )
    else:
        x_attention = _seq(seen["q.in"])
        q_full = _seq(seen["q.out"])
        k_full = _seq(seen["k.out"])
        v_full = _seq(seen["v.out"])
    head_dim = q_full.shape[-1] // heads
    kv_heads = k_full.shape[-1] // head_dim
    group = heads // kv_heads

    # What is dotted: after any q/k norm and rotary turn, as the attention function saw it.
    q_pre = q_full[t].astype(np.float64)
    k_pre = k_full[:keys].astype(np.float64)
    qk_norm: dict[str, Any] | None = None
    if recipe.q_norm and "q_norm.out" in seen:
        layer = loaded.layers[index]
        q_in = _seq(seen["q_norm.in"])
        q_out = _seq(seen["q_norm.out"])
        k_in = _seq(seen["k_norm.in"])
        k_out = _seq(seen["k_norm.out"])
        if recipe.qk_norm == "head":
            q_rows_in = q_in[t].reshape(heads, head_dim)
            q_rows_out = q_out[t].reshape(heads, head_dim)
            k_rows_in = k_in[:keys].reshape(keys * kv_heads, head_dim)
            k_rows_out = k_out[:keys].reshape(keys * kv_heads, head_dim)
        else:
            q_rows_in = q_in[t].reshape(1, -1)
            q_rows_out = q_out[t].reshape(1, -1)
            k_rows_in = k_in[:keys].reshape(keys, -1)
            k_rows_out = k_out[:keys].reshape(keys, -1)
        qk_norm = {
            "kind": recipe.qk_norm,
            "q": _norm_rows(_module(layer, recipe.q_norm), q_rows_in, q_rows_out, dtype),
            "k": _norm_rows(_module(layer, recipe.k_norm), k_rows_in, k_rows_out, dtype),
        }
        q_pre = q_out[t].reshape(-1).astype(np.float64)
        k_pre = k_out[:keys].reshape(keys, -1).astype(np.float64)

    scale = recipe.scale
    if "query" in seen:
        query = _seq(seen["query"])  # [heads, positions, head_dim]
        key = _seq(seen["key"])  # [kv heads, positions, head_dim]
        weights = _seq(seen["weights"])
        q_dot = query[:, t, :].reshape(-1).astype(np.float64)
        k_dot = key[:, :keys, :].transpose(1, 0, 2).reshape(keys, -1).astype(np.float64)
        scaling = seen.get("scaling")
        scale = float(scaling) if scaling is not None else head_dim**-0.5
    else:
        weights = _array(outputs.attentions[index][0])
        q_dot = q_pre.copy()
        k_dot = k_pre.copy()
        if scale is None:
            scale = head_dim**-0.5

    rotary: dict[str, Any] | None = None
    if "rotary" in seen:
        cos = _array(seen["rotary"][0][0])[:keys]
        sin = _array(seen["rotary"][1][0])[:keys]
        if cos.ndim == 2:
            rotary = {"dims": int(cos.shape[-1]), "cos": _encode(cos), "sin": _encode(sin)}
            turned_q = np.concatenate(
                [
                    _rotate(q_pre[h * head_dim : (h + 1) * head_dim], cos[t], sin[t])
                    for h in range(heads)
                ]
            )
            rotary["matches"] = _close(turned_q, q_dot, dtype)
    elif "query" in seen:
        # Without a rotation the dotted query is the projection's, unless the model scales
        # it first (OPT): that factor moves to the score's scale.
        denominator = float(q_pre @ q_pre)
        if denominator > 0:
            ratio = float(q_dot @ q_pre) / denominator
            if abs(ratio - 1) > 1e-3:
                scale *= ratio
                q_dot = q_pre.copy()

    scores = np.zeros((heads, keys))
    for h in range(heads):
        g = h // group
        scores[h] = (
            k_dot[:, g * head_dim : (g + 1) * head_dim] @ q_dot[h * head_dim : (h + 1) * head_dim]
        )
    scores *= scale
    probs = weights[:, t, :keys].astype(np.float64)
    shares_match = _close(_softmax(scores), probs, dtype)

    mixed = _seq(seen["o.in"])[t]
    values = v_full[:keys].astype(np.float64)
    silenced = sorted(int(h) for h in ((ablate or {}).get("heads") or {}).get(str(index), []))
    expected = np.zeros(heads * head_dim)
    for h in range(heads):
        if h in silenced:
            continue
        g = h // group
        expected[h * head_dim : (h + 1) * head_dim] = (
            probs[h] @ values[:, g * head_dim : (g + 1) * head_dim]
        )
    o_module = _module(loaded.layers[index], recipe.o)
    attention_out = _seq(seen["o.out"])[t]
    qkv_module = _module(loaded.layers[index], recipe.qkv or recipe.q)
    bias = {
        "q": _bias(qkv_module) is not None,
        "k": _bias(_module(loaded.layers[index], recipe.qkv or recipe.k)) is not None,
        "v": _bias(_module(loaded.layers[index], recipe.qkv or recipe.v)) is not None,
        "o": _bias(o_module) is not None,
    }
    record["attention"] = {
        "heads": heads,
        "kvHeads": kv_heads,
        "headDim": head_dim,
        "keys": keys,
        "inputs": _encode(x_attention[:keys]),
        "q": _encode(q_full[t]),
        "k": _encode(k_full[:keys]),
        "v": _encode(v_full[:keys]),
        "bias": bias,
        "qkNorm": qk_norm,
        "rotary": rotary,
        "qDot": _encode(q_dot),
        "kDot": _encode(k_dot),
        "scale": scale,
        "scores": _encode(scores),
        "probs": _encode(probs),
        "mixed": _encode(mixed),
        "output": _encode(attention_out),
        "silenced": silenced,
        "matches": bool(shares_match and _close(expected, mixed, dtype)),
    }

    # The MLP.
    mlp_in = _seq(seen["up.in"])[t]
    up = _seq(seen["up.out"])[t]
    down_in = _seq(seen["down.in"])[t]
    mlp_out = _seq(seen["down.out"])[t]
    gated = recipe.gate is not None
    if gated:
        gate = _seq(seen["gate.out"])[t]
        act = _seq(seen["act.out"])[t] if "act.out" in seen else down_in / up
        activation = activation_name(gate, act, dtype)
        product_match = _close(act.astype(np.float64) * up, down_in, dtype)
    else:
        gate = None
        act = down_in
        activation = activation_name(up, act, dtype)
        product_match = True
    record["mlp"] = {
        "gated": gated,
        "activation": activation,
        "input": _encode(mlp_in),
        "gate": _encode(gate) if gate is not None else None,
        "up": _encode(up),
        "act": _encode(act),
        "product": _encode(down_in) if gated else None,
        "output": _encode(mlp_out),
        "bias": {
            "gate": gated and _bias(_module(loaded.layers[index], recipe.gate)) is not None,
            "up": _bias(_module(loaded.layers[index], recipe.up)) is not None,
            "down": _bias(_module(loaded.layers[index], recipe.down)) is not None,
        },
        "matches": bool(product_match and activation != "other"),
    }

    # How the parts add up to the layer's output.
    x = h_in[t].astype(np.float64)
    a = attention_out.astype(np.float64)
    m = mlp_out.astype(np.float64)
    mid: Any = None
    if recipe.style == "pre":
        mid = _seq(seen["norm.mlp.in"])[t]
        composed = mid.astype(np.float64) + m
        parts_match = _close(x + a, mid, dtype)
    elif recipe.style == "parallel":
        composed = x + a + m
        parts_match = True
    elif recipe.style == "post":
        mid = _seq(seen["norm.attentionOut.out"])[t]
        composed = _seq(seen["norm.mlpOut.out"])[t]
        parts_match = _close(_seq(seen["norm.attentionOut.in"])[t], x + a, dtype) and _close(
            _seq(seen["norm.mlpOut.in"])[t], mid.astype(np.float64) + m, dtype
        )
    else:  # sandwich
        mid = mlp_in
        attention_normed = _seq(seen["norm.attentionOut.out"])[t]
        mlp_normed = _seq(seen["norm.mlpOut.out"])[t]
        composed = mid.astype(np.float64) + mlp_normed
        parts_match = _close(x + attention_normed, mid, dtype)
    record["mid"] = _encode(mid) if mid is not None else None
    record["matches"] = bool(
        parts_match
        and _close(composed, h_out[t], dtype)
        and all(norm["matches"] for norm in norms.values())
    )
    return record


# --- The two ends ----------------------------------------------------------------------

# Learned position tables, and the offset some families add to the position.
POSITION_TABLES = (
    ("transformer.wpe", 0),
    ("transformer.positions_embed", 0),
    ("model.decoder.embed_positions", 2),
    ("bert.embeddings.position_embeddings", 0),
    ("embeddings.position_embeddings", 0),
)
# BERT adds a segment row and normalizes the sum, under either of two roots.
SEGMENT_TABLES = ("bert.embeddings.token_type_embeddings", "embeddings.token_type_embeddings")
EMBEDDING_NORMS = ("bert.embeddings.LayerNorm", "embeddings.LayerNorm")


def _find(model: Any, paths: tuple[str, ...]) -> Any:
    return next((m for m in (base._attribute(model, p) for p in paths) if m is not None), None)


def _first_state(loaded: base.Loaded, input_ids: Any, ablate: dict[str, Any] | None) -> Any:
    import torch

    seen: dict[str, Any] = {}

    def keep(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        seen["state"] = _first_arg(args, kwargs).detach()

    handles = base._ablation_hooks(loaded, ablate)
    handles.append(loaded.layers[0].register_forward_pre_hook(keep, with_kwargs=True))
    try:
        with torch.inference_mode():
            loaded.model(input_ids=input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return _seq(seen["state"])


def record_embedding(
    loaded: base.Loaded, input_ids: Any, ablate: dict[str, Any] | None, position: int
) -> dict[str, Any]:
    import numpy as np
    import torch

    model = loaded.model
    dtype = loaded.dtype
    token_id = int(input_ids[0, position])
    table = model.get_input_embeddings()
    parts: list[dict[str, Any]] = [
        {"name": "token", "index": token_id, "row": _array(table.weight[token_id])}
    ]
    project = base._attribute(model, "model.decoder.project_in")
    for path, offset in POSITION_TABLES:
        positions = base._attribute(model, path)
        if positions is not None:
            parts.append(
                {
                    "name": "position",
                    "index": position + offset,
                    "row": _array(positions.weight[position + offset]),
                }
            )
            break
    segments = _find(model, SEGMENT_TABLES)
    if segments is not None:
        parts.append({"name": "segment", "index": 0, "row": _array(segments.weight[0])})
    with torch.inference_mode():
        projected = (
            _array(project(table.weight[token_id].unsqueeze(0))[0]) if project is not None else None
        )
    total = (projected if projected is not None else parts[0]["row"]).astype(np.float64)
    for part in parts[1:]:
        total = total + part["row"]
    state = _first_state(loaded, input_ids, ablate)[position]
    norm = None
    layer_norm = _find(model, EMBEDDING_NORMS)
    if layer_norm is not None:
        with torch.inference_mode():
            normed = _array(layer_norm(torch.tensor(total, dtype=table.weight.dtype)))
        norm = norm_record(layer_norm, total.astype(np.float32), normed, dtype)
        final = normed
    else:
        final = total
    return {
        "position": position,
        "id": token_id,
        "parts": [
            {"name": part["name"], "index": part["index"], "row": _encode(part["row"])}
            for part in parts
        ],
        "projected": _encode(projected) if projected is not None else None,
        "sum": _encode(total),
        "norm": norm,
        "output": _encode(state),
        "matches": _close(final, state, dtype),
    }


def record_output(
    loaded: base.Loaded, input_ids: Any, ablate: dict[str, Any] | None
) -> dict[str, Any]:
    import numpy as np
    import torch

    model = loaded.model
    dtype = loaded.dtype
    if not loaded.causal:
        raise EngineError("This model does not predict a next token")
    seen: dict[str, Any] = {}
    last_layer = loaded.layers[len(loaded.layers) - 1]

    def keep(_module: Any, _args: Any, output: Any) -> None:
        seen["state"] = base._first(output).detach()

    handles = base._ablation_hooks(loaded, ablate)
    handles.append(last_layer.register_forward_hook(keep))
    try:
        with torch.inference_mode():
            logits = model(input_ids=input_ids).logits[0, -1].float()
    finally:
        for handle in handles:
            handle.remove()
    state = seen["state"][0, -1]
    norm_module = next(
        (m for m in (base._attribute(model, p) for p in base.FINAL_NORMS) if m is not None), None
    )
    project = next(
        (m for m in (base._attribute(model, p) for p in base.OUTPUT_PROJECTIONS) if m is not None),
        None,
    )
    with torch.inference_mode():
        normed = norm_module(state) if norm_module is not None else state
        projected = project(normed) if project is not None else None
    head = model.get_output_embeddings()
    values, indices = logits.topk(TOP_OUTPUTS)
    log_total = float(torch.logsumexp(logits.double(), dim=-1))
    vector = _array(projected if projected is not None else normed)
    weight = _array(head.weight[indices])
    bias = _bias(head)
    computed = weight.astype(np.float64) @ vector.astype(np.float64)
    if bias is not None:
        computed = computed + _array(bias[indices])
    return {
        "position": int(input_ids.shape[1]) - 1,
        "input": _encode(_array(state)),
        "norm": (
            norm_record(norm_module, _array(state), _array(normed), dtype)
            if norm_module is not None
            else None
        ),
        "projected": _encode(_array(projected)) if projected is not None else None,
        "vector": _encode(vector),
        "vocab": int(logits.shape[-1]),
        "ids": indices.tolist(),
        "logits": values.tolist(),
        "logTotal": log_total,
        "bias": bias is not None,
        "matches": _close(computed, values.cpu().numpy(), dtype),
    }


# --- Weights ---------------------------------------------------------------------------

LAYER_MATRICES = ("q", "k", "v", "o", "gate", "up", "down")
MODEL_MATRICES = ("embed", "position", "unembed", "projectIn", "projectOut")


def _layer_matrix(loaded: base.Loaded, layer: int, matrix: str) -> tuple[Any, Any, int]:
    """The [outputs, inputs] weights, the bias and the row offset of one matrix."""
    recipe = recipe_for(loaded)
    module_layer = loaded.layers[layer]
    if matrix in ("q", "k", "v") and recipe.qkv:
        module = _module(module_layer, recipe.qkv)
        return _weight_matrix(module), _bias(module), ("q", "k", "v").index(matrix)
    path = {
        "q": recipe.q,
        "k": recipe.k,
        "v": recipe.v,
        "o": recipe.o,
        "gate": recipe.gate,
        "up": recipe.up,
        "down": recipe.down,
    }[matrix]
    if path is None:
        raise EngineError(f"This model has no {matrix} matrix", INVALID_PARAMS)
    module = _module(module_layer, path)
    return _weight_matrix(module), _bias(module), -1


def weights_slice(
    loaded: base.Loaded, layer: int, matrix: str, index: int, axis: str
) -> dict[str, Any]:
    model = loaded.model
    if matrix in LAYER_MATRICES:
        if not 0 <= layer < len(loaded.layers):
            raise EngineError(f"There is no layer {layer}", INVALID_PARAMS)
        weight, bias, part = _layer_matrix(loaded, layer, matrix)
        if part >= 0:
            recipe = recipe_for(loaded)
            outputs = weight.shape[0] // 3
            if recipe.qkv_layout == "neox":
                head_dim = outputs // loaded.heads
                head, offset = divmod(index, head_dim)
                row = head * 3 * head_dim + part * head_dim + offset
            else:
                row = part * outputs + index
            if axis != "row" or not 0 <= index < outputs:
                raise EngineError("Out of range", INVALID_PARAMS)
            return {
                "values": _encode(_array(weight[row])),
                "bias": float(bias[row].detach()) if bias is not None else None,
            }
    elif matrix == "embed":
        weight, bias = model.get_input_embeddings().weight, None
    elif matrix == "unembed":
        head = model.get_output_embeddings()
        if head is None:
            raise EngineError("This model has no output layer", INVALID_PARAMS)
        weight, bias = head.weight, _bias(head)
    elif matrix == "position":
        found = _find(model, tuple(path for path, _ in POSITION_TABLES))
        if found is None:
            raise EngineError("This model has no position table", INVALID_PARAMS)
        weight, bias = found.weight, None
    elif matrix in ("projectIn", "projectOut"):
        path = "model.decoder.project_in" if matrix == "projectIn" else "model.decoder.project_out"
        found = base._attribute(model, path)
        if found is None:
            raise EngineError("This model has no such projection", INVALID_PARAMS)
        weight, bias = _weight_matrix(found), _bias(found)
    else:
        raise EngineError(f"Unknown matrix {matrix}", INVALID_PARAMS)
    if axis == "row":
        if not 0 <= index < weight.shape[0]:
            raise EngineError("Out of range", INVALID_PARAMS)
        return {
            "values": _encode(_array(weight[index])),
            "bias": float(bias[index].detach()) if bias is not None else None,
        }
    if not 0 <= index < weight.shape[1]:
        raise EngineError("Out of range", INVALID_PARAMS)
    return {"values": _encode(_array(weight[:, index])), "bias": None}


# --- Methods ---------------------------------------------------------------------------


def _current(trace: int) -> tuple[base.Loaded, base.LastTrace]:
    last = base._last
    loaded = base._loaded
    if last is None or loaded is None or last.id != trace or last.input_ids is None:
        raise EngineError("The trace is out of date. Run it again.", TRACE_GONE)
    return loaded, last


def _cached(last: base.LastTrace, key: tuple[Any, ...], make: Any) -> dict[str, Any]:
    details = last.details if last.details is not None else {}
    last.details = details
    if key in details:
        return details[key]  # type: ignore[no-any-return]
    value = make()
    if len(details) >= CACHE_SIZE:
        details.pop(next(iter(details)))
    details[key] = value
    return value  # type: ignore[no-any-return]


@method("inference.layer")
def layer_detail(trace: int, layer: int, position: int) -> dict[str, Any]:
    """Every vector layer `layer` works with for the token at `position`."""
    with base._lock:
        loaded, last = _current(trace)
        count = int(last.input_ids.shape[1])
        if not 0 <= layer < len(loaded.layers):
            raise EngineError(f"There is no layer {layer}", INVALID_PARAMS)
        if not 0 <= position < count:
            raise EngineError(f"There is no token {position}", INVALID_PARAMS)
        return _cached(
            last,
            ("layer", layer, position),
            lambda: record_layer(loaded, last.input_ids, last.ablate, layer, position),
        )


@method("inference.embedding")
def embedding_detail(trace: int, position: int) -> dict[str, Any]:
    """How the token at `position` becomes the first vector of the stream."""
    with base._lock:
        loaded, last = _current(trace)
        if not 0 <= position < int(last.input_ids.shape[1]):
            raise EngineError(f"There is no token {position}", INVALID_PARAMS)
        return _cached(
            last,
            ("embedding", position),
            lambda: record_embedding(loaded, last.input_ids, last.ablate, position),
        )


@method("inference.output")
def output_detail(trace: int) -> dict[str, Any]:
    """How the last token's vector becomes scores and probabilities for the next token."""
    with base._lock:
        loaded, last = _current(trace)
        return _cached(
            last, ("output",), lambda: record_output(loaded, last.input_ids, last.ablate)
        )


@method("inference.weights")
def weights_detail(
    trace: int, layer: int, matrix: str, index: int, axis: str = "row"
) -> dict[str, Any]:
    """One row (an output's weights) or column (an input's weights) of a weight matrix."""
    if axis not in ("row", "column"):
        raise EngineError("Axis must be row or column", INVALID_PARAMS)
    if matrix not in LAYER_MATRICES and matrix not in MODEL_MATRICES:
        raise EngineError(f"Unknown matrix {matrix}", INVALID_PARAMS)
    with base._lock:
        loaded, last = _current(trace)
        return _cached(
            last,
            ("weights", layer, matrix, index, axis),
            lambda: weights_slice(loaded, layer, matrix, index, axis),
        )
