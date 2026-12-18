import math

import torch
import torch.nn.functional as F
from torch import nn


def silence(x, units, axis=1, value=0.0):
    """Sets maps or units along `axis` to `value`, as the ablation in TrainLoss does."""
    x = x.clone()
    index = [slice(None)] * x.dim()
    index[axis] = list(units)
    x[tuple(index)] = value
    return x


class MiniGRUTagger(nn.Module):
    """Mini GRU tagger, as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.words = nn.Embedding(30, 8)
        self.gru = nn.GRU(8, 8, batch_first=True)
        self.norm = nn.LayerNorm(8)
        self.tags = nn.Linear(8, 5)

    def forward(self, tokens):
        x = self.words(tokens)
        x, _ = self.gru(x)
        x = silence(x, [0, 3], axis=-1)  # ablation
        x = self.norm(x)
        x = self.tags(x)  # logits; softmax gives the probabilities
        return x
