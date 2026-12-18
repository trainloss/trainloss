"""Carries a checkpoint's trained weights into an edited copy of its architecture.

An edited model starts from the checkpoint instead of from random numbers:

- tensors whose shape is unchanged are copied;
- added layers start as copies of the last trained layer with their output projections
  set to zero, so in a pre-norm model each one passes the stream through unchanged until
  it is trained;
- added attention heads and feed-forward units copy trained ones, and the weights that
  carry their output into the stream start at zero, so the model's output is unchanged;
- removed layers, heads and units are dropped, keeping the rest as trained;
- other changes, such as the width, keep the part of each tensor that still fits and
  repeat it where the tensor grew. Those models no longer compute what the checkpoint
  did, and the report says so.

Query heads that share key and value heads keep their group: when heads are added, the
trained heads keep reading the same key and value head.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# The projections that write a sublayer's result into the residual stream, by the end of
# their parameter names.
OUTPUT_PROJECTIONS = (
    "o_proj",
    "out_proj",
    "attn.c_proj",
    "mlp.c_proj",
    "down_proj",
    "fc2",
    "dense_4h_to_h",
    "mlp.fc_out",
    "attention.dense",
)


@dataclass
class Adaptation:
    """How an edited model's weights were made from the checkpoint's."""

    copied: int = 0
    reshaped: int = 0
    fresh: int = 0
    added_layers: int = 0
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "copied": self.copied,
            "reshaped": self.reshaped,
            "fresh": self.fresh,
            "addedLayers": self.added_layers,
            "notes": self.notes,
        }


def _layer_prefix(model: Any, layers: Any) -> str | None:
    for name, module in model.named_modules():
        if module is layers:
            return str(name)
    return None


def is_output_projection(name: str) -> bool:
    """Whether a parameter belongs to a projection that writes into the residual stream."""
    stem = name.rsplit(".", 1)[0]
    return any(stem == end or stem.endswith(f".{end}") for end in OUTPUT_PROJECTIONS)


def fit_tensor(source: Any, shape: tuple[int, ...], zero_new: set[int] | None = None) -> Any:
    """Source values in a new shape: each axis keeps its first entries and repeats them
    where it grew. Axes in `zero_new` fill their new entries with zeros instead."""
    import torch

    out = source
    for axis, size in enumerate(shape):
        have = out.shape[axis]
        if have == size:
            continue
        if size < have:
            out = out.narrow(axis, 0, size)
            continue
        if zero_new and axis in zero_new:
            pad_shape = list(out.shape)
            pad_shape[axis] = size - have
            out = torch.cat([out, out.new_zeros(pad_shape)], dim=axis)
        else:
            index = torch.arange(size, device=out.device) % have
            out = out.index_select(axis, index)
    return out


def _input_axis(module: Any) -> int:
    """The axis of a weight that reads the layer's input: 1 for Linear, 0 for GPT-2's Conv1D."""
    return 0 if type(module).__name__ == "Conv1D" else 1


def query_head_sources(
    heads: int, kv_heads: int, old_heads: int, old_kv: int
) -> list[tuple[int, bool]] | None:
    """For each query head of the edited model, the trained head it starts as and whether
    it is new. Trained heads keep their key and value group; a new head copies a trained
    head of its group. Returns None when the groups cannot be kept, such as when the key
    and value heads change."""
    if kv_heads != old_kv or heads % kv_heads or old_heads % old_kv:
        return None
    new_size, old_size = heads // kv_heads, old_heads // old_kv
    plan: list[tuple[int, bool]] = []
    for head in range(heads):
        group, rank = divmod(head, new_size)
        plan.append((group * old_size + rank % old_size, rank >= old_size))
    return plan


def _remap_heads(
    values: Any, axis: int, plan: list[tuple[int, bool]], head_dim: int, zero_new: bool
) -> Any:
    """Rearranges per-head slices along an axis as `plan` says; new heads are copies, or
    zeros when `zero_new` is set."""
    import torch

    pieces = []
    for source, new in plan:
        piece = values.narrow(axis, source * head_dim, head_dim)
        pieces.append(torch.zeros_like(piece) if new and zero_new else piece)
    return torch.cat(pieces, dim=axis)


def adapt_weights(
    edited: Any,
    edited_layers: Any,
    original: Any,
    original_layers: Any,
    edited_config: Any,
    original_config: Any,
) -> Adaptation:
    """Fills `edited` with `original`'s weights, as the module docstring describes."""
    import torch

    report = Adaptation()
    prefix = _layer_prefix(edited, edited_layers)
    source_prefix = _layer_prefix(original, original_layers)
    old_count = len(original_layers)
    new_count = len(edited_layers)
    report.added_layers = max(0, new_count - old_count)
    state = original.state_dict()
    modules = dict(edited.named_modules())
    pattern = re.compile(rf"^{re.escape(prefix)}\.(\d+)\.(.+)$") if prefix else None

    def number(config: Any, *names: str) -> int | None:
        for name in names:
            value = getattr(config, name, None)
            if isinstance(value, int):
                return value
        return None

    heads = number(edited_config, "num_attention_heads", "n_head")
    old_heads = number(original_config, "num_attention_heads", "n_head")
    kv = number(edited_config, "num_key_value_heads") or heads
    old_kv = number(original_config, "num_key_value_heads") or old_heads
    head_dim = getattr(edited_config, "head_dim", None)
    old_head_dim = getattr(original_config, "head_dim", None)
    hidden = number(edited_config, "hidden_size", "n_embd", "d_model")
    old_hidden = number(original_config, "hidden_size", "n_embd", "d_model")
    if head_dim is None and heads and hidden:
        head_dim = hidden // heads
    if old_head_dim is None and old_heads and old_hidden:
        old_head_dim = old_hidden // old_heads
    sources = (
        query_head_sources(heads, kv or heads, old_heads, old_kv or old_heads)
        if heads and old_heads and heads != old_heads and head_dim == old_head_dim
        else None
    )
    vocab = number(edited_config, "vocab_size")
    old_vocab = number(original_config, "vocab_size")

    with torch.no_grad():
        for name, parameter in edited.named_parameters():
            layer: int | None = None
            source_name = name
            if pattern and source_prefix is not None:
                match = pattern.match(name)
                if match:
                    layer = int(match.group(1))
                    source_layer = min(layer, old_count - 1)
                    source_name = f"{source_prefix}.{source_layer}.{match.group(2)}"
            source = state.get(source_name)
            if source is None:
                report.fresh += 1
                continue
            source = source.to(parameter.dtype)
            module = modules.get(name.rsplit(".", 1)[0])
            output = is_output_projection(name)
            stem = name.rsplit(".", 1)[0]
            is_weight = name.endswith(".weight") and source.dim() == 2
            values = source
            if sources and is_weight and head_dim:
                in_axis = _input_axis(module)
                if stem.endswith("q_proj"):
                    values = _remap_heads(values, 1 - in_axis, sources, head_dim, zero_new=False)
                elif stem.endswith("o_proj"):
                    values = _remap_heads(values, in_axis, sources, head_dim, zero_new=True)
            elif sources and name.endswith(".bias") and stem.endswith("q_proj") and head_dim:
                values = _remap_heads(values, 0, sources, head_dim, zero_new=False)
            zero_axes: set[int] = set()
            if output and is_weight:
                zero_axes.add(_input_axis(module))
            if vocab and old_vocab and vocab > old_vocab:
                zero_axes.update(
                    axis
                    for axis, size in enumerate(parameter.shape)
                    if size == vocab and values.shape[axis] == old_vocab
                )
            fitted = fit_tensor(values, tuple(parameter.shape), zero_axes)
            if layer is not None and layer >= old_count and output:
                fitted = torch.zeros_like(fitted)
            parameter.copy_(fitted)
            if tuple(source.shape) == tuple(parameter.shape) and values is source:
                report.copied += 1
            else:
                report.reshaped += 1
    if report.added_layers:
        starts = "layer starts" if report.added_layers == 1 else "layers start"
        report.notes.append(
            f"{report.added_layers} added {starts} as a copy of the last trained layer "
            "with its output switched off."
        )
    return report
