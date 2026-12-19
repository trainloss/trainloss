import math

import torch
import torch.nn.functional as F
from torch import nn


def causal_mask(size, device=None):
    """True above the diagonal: each position may not look at later ones."""
    return torch.ones(size, size, dtype=torch.bool, device=device).triu(1)


class SharedBias(nn.Module):
    """The bias of an output layer that reuses an embedding table as its weights."""

    def __init__(self, units):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(units))


class MiniDecoderOnlyModel(nn.Module):
    """Mini decoder-only model, as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(40, 16)
        self.tokens_positions = nn.Embedding(16, 16)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=16,
                nhead=2,
                dim_feedforward=64,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            ),
            num_layers=2,
            norm=nn.LayerNorm(16),
            enable_nested_tensor=False,
        )
        self.head = SharedBias(40)

    def forward(self, tokens):
        x = self.tokens(tokens)
        x = x + self.tokens_positions(torch.arange(x.shape[1], device=x.device))
        mask = causal_mask(x.shape[1], x.device)
        x = self.blocks(x, mask=mask, is_causal=True)
        x = F.linear(x, self.tokens.weight, self.head.bias)  # logits; softmax gives the probabilities
        return x
