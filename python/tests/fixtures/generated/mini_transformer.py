import math

import torch
import torch.nn.functional as F
from torch import nn


def sinusoids(positions, width, device=None):
    """Sinusoidal position encodings from "Attention Is All You Need"."""
    position = torch.arange(positions, device=device, dtype=torch.float32)[:, None]
    rates = 10000 ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width)
    table = torch.zeros(positions, width, device=device)
    table[:, 0::2] = torch.sin(position / rates)
    table[:, 1::2] = torch.cos(position / rates[: width // 2])
    return table


def causal_mask(size, device=None):
    """True above the diagonal: each position may not look at later ones."""
    return torch.ones(size, size, dtype=torch.bool, device=device).triu(1)


class MiniTransformer(nn.Module):
    """Mini Transformer, as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.source_embedding = nn.Embedding(60, 16)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=16, nhead=4, dim_feedforward=32, dropout=0.0, batch_first=True
            ),
            num_layers=2,
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                d_model=16, nhead=4, dim_feedforward=32, dropout=0.0, batch_first=True
            ),
            num_layers=2,
        )

    def forward(self, source, target):
        x = self.source_embedding(source)
        x = x * math.sqrt(16) + sinusoids(x.shape[1], 16, x.device)
        x = self.encoder(x)
        memory_encoder = x
        x = self.source_embedding(target)
        x = x * math.sqrt(16) + sinusoids(x.shape[1], 16, x.device)
        mask = causal_mask(x.shape[1], x.device)
        for index, block in enumerate(self.decoder.layers):
            if index in [1]:  # skipped (ablation)
                continue
            x = block(x, memory_encoder, tgt_mask=mask, tgt_is_causal=True)
        if self.decoder.norm is not None:
            x = self.decoder.norm(x)
        x = F.linear(x, self.source_embedding.weight)  # logits; softmax gives the probabilities
        return x
