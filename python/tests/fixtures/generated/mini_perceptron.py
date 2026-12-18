import math

import torch
import torch.nn.functional as F
from torch import nn


class FixedLinear(nn.Module):
    """Connections wired once at random and never trained, like the Mark I's plugboard."""

    def __init__(self, inputs, units, density):
        super().__init__()
        wired = (torch.rand(units, inputs) < density).float()
        signs = torch.randint(0, 2, (units, inputs)).float() * 2 - 1
        self.register_buffer("weight", wired * signs)

    def forward(self, x):
        return F.linear(x, self.weight)


class MiniPerceptron(nn.Module):
    """Mini perceptron, as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.association_units = FixedLinear(36, 20, density=1.0000)
        self.response_units = nn.Linear(20, 3, bias=False)

    def forward(self, x):
        x = torch.flatten(x, 1)
        x = (self.association_units(x) > 0).float()
        x = (self.response_units(x) > 0).float()
        return x
