import math

import torch
import torch.nn.functional as F
from torch import nn


class NETtalk(nn.Module):
    """NETtalk, as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(203, 80)
        self.phonemes = nn.Linear(80, 26)

    def forward(self, x):
        x = torch.sigmoid(self.hidden(x))
        x = torch.sigmoid(self.phonemes(x))
        return x
