import math

import torch
import torch.nn.functional as F
from torch import nn


class MiniAlexNet(nn.Module):
    """Mini AlexNet, as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=5, stride=2, padding=2)
        self.norm1 = nn.LocalResponseNorm(5, alpha=0.0005, beta=0.75, k=2.0)
        self.pool1 = nn.MaxPool2d(3, stride=2)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, groups=2)
        self.pool2 = nn.AvgPool2d(2, padding=1)
        self.fc6 = nn.Linear(400, 32)
        self.fc8 = nn.Linear(32, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.norm1(x)
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc6(x))
        x = self.fc8(x)  # logits; softmax gives the probabilities
        return x
