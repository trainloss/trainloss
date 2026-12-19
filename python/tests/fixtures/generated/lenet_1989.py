import math

import torch
import torch.nn.functional as F
from torch import nn


def scaled_tanh(x):
    """LeCun's squashing function: 1.7159 tanh(2x / 3)."""
    return 1.7159 * torch.tanh(2 * x / 3)


class MapConv2d(nn.Module):
    """A convolution whose filters each read their own list of input maps.

    LeNet-5's C3 and the 1989 LeNet's H2 connect each map to only some maps of the layer
    before. `bias="unit"` gives every output unit its own bias, as the 1989 LeNet does.
    """

    def __init__(self, maps, kernel_size, stride=1, padding=0, bias="map", out_size=None):
        super().__init__()
        self.maps = [list(read) for read in maps]
        self.filters = nn.ModuleList(
            nn.Conv2d(len(read), 1, kernel_size, stride, padding, bias=bias == "map")
            for read in self.maps
        )
        self.bias = nn.Parameter(torch.zeros(len(self.maps), *out_size)) if bias == "unit" else None

    def forward(self, x):
        y = torch.cat([conv(x[:, read]) for conv, read in zip(self.filters, self.maps)], dim=1)
        return y if self.bias is None else y + self.bias


class LeNet1989(nn.Module):
    """LeNet (1989), as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.h1 = MapConv2d(
            [[0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0], [0]],
            kernel_size=5,
            stride=2,
            padding=2,
            bias="unit",
            out_size=(8, 8),
        )
        self.h2 = MapConv2d(
            [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [1, 2, 3, 4, 5, 6, 7, 8],
                [2, 3, 4, 5, 6, 7, 8, 9],
                [3, 4, 5, 6, 7, 8, 9, 10],
                [4, 5, 6, 7, 8, 9, 10, 11],
                [5, 6, 7, 8, 9, 10, 11, 0],
                [6, 7, 8, 9, 10, 11, 0, 1],
                [7, 8, 9, 10, 11, 0, 1, 2],
                [8, 9, 10, 11, 0, 1, 2, 3],
                [9, 10, 11, 0, 1, 2, 3, 4],
                [10, 11, 0, 1, 2, 3, 4, 5],
                [11, 0, 1, 2, 3, 4, 5, 6],
            ],
            kernel_size=5,
            stride=2,
            padding=2,
            bias="unit",
            out_size=(4, 4),
        )
        self.h3 = nn.Linear(192, 30)
        self.output = nn.Linear(30, 10)

    def forward(self, x):
        x = scaled_tanh(self.h1(x))
        x = scaled_tanh(self.h2(x))
        x = torch.flatten(x, 1)
        x = scaled_tanh(self.h3(x))
        x = scaled_tanh(self.output(x))
        return x
