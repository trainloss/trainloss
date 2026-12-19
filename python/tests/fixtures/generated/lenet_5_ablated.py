import math

import torch
import torch.nn.functional as F
from torch import nn


def scaled_tanh(x):
    """LeCun's squashing function: 1.7159 tanh(2x / 3)."""
    return 1.7159 * torch.tanh(2 * x / 3)


def silence(x, units, axis=1, value=0.0):
    """Sets maps or units along `axis` to `value`, as the ablation in TrainLoss does."""
    x = x.clone()
    index = [slice(None)] * x.dim()
    index[axis] = list(units)
    x[tuple(index)] = value
    return x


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


class Subsample(nn.Module):
    """LeNet's subsampling: add each window, then scale and shift each map."""

    def __init__(self, channels, size, stride=None):
        super().__init__()
        self.size = size
        self.stride = stride or size
        self.coef = nn.Parameter(torch.full((channels,), 1 / size**2))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        summed = F.avg_pool2d(x, self.size, self.stride) * self.size**2
        return summed * self.coef[None, :, None, None] + self.bias[None, :, None, None]


class RBFOutput(nn.Module):
    """Squared distance from the input to a stored pattern for each class. Smaller wins."""

    def __init__(self, inputs, classes):
        super().__init__()
        self.centers = nn.Parameter(torch.randint(0, 2, (classes, inputs)).float() * 2 - 1)

    def forward(self, x):
        return ((x[:, None, :] - self.centers[None]) ** 2).sum(-1)


class LeNet5Ablated(nn.Module):
    """LeNet-5 ablated, as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, kernel_size=5)
        self.s2 = Subsample(6, 2)
        self.c3 = MapConv2d(
            [
                [0, 1, 2],
                [1, 2, 3],
                [2, 3, 4],
                [3, 4, 5],
                [0, 4, 5],
                [0, 1, 5],
                [0, 1, 2, 3],
                [1, 2, 3, 4],
                [2, 3, 4, 5],
                [0, 3, 4, 5],
                [0, 1, 4, 5],
                [0, 1, 2, 5],
                [0, 1, 3, 4],
                [1, 2, 4, 5],
                [0, 2, 3, 5],
                [0, 1, 2, 3, 4, 5],
            ],
            kernel_size=5,
        )
        self.s4 = Subsample(16, 2)
        self.c5 = nn.Conv2d(16, 120, kernel_size=5)
        self.f6 = nn.Linear(120, 84)
        self.output = RBFOutput(84, 10)

    def forward(self, x):
        x = scaled_tanh(self.c1(x))
        x = scaled_tanh(self.s2(x))
        x = scaled_tanh(self.c3(x))
        x = silence(x, [2, 5], axis=1)  # ablation
        x = scaled_tanh(self.s4(x))
        x = scaled_tanh(self.c5(x))
        x = torch.flatten(x, 1)
        x = scaled_tanh(self.f6(x))
        x = self.output(x)  # distances; the smallest wins
        x = silence(x, [3], axis=1, value=float("inf"))  # ablation
        return x
