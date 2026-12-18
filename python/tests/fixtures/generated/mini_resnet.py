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


class Bottleneck(nn.Module):
    """A ResNet bottleneck block: 1 × 1 reduce, 3 × 3, 1 × 1 expand, plus a shortcut.

    The stride sits on the first 1 × 1 convolution, as in the paper. torchvision's
    ResNet-50 (v1.5) moves it to the 3 × 3 convolution.
    """

    def __init__(self, inputs, width, expansion, stride):
        super().__init__()
        out = width * expansion
        self.conv1 = nn.Conv2d(inputs, width, 1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, out, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out)
        self.downsample = None
        if stride != 1 or inputs != out:
            self.downsample = nn.Sequential(
                nn.Conv2d(inputs, out, 1, stride=stride, bias=False), nn.BatchNorm2d(out)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        shortcut = x if self.downsample is None else self.downsample(x)
        return F.relu(out + shortcut)


class MiniResNet(nn.Module):
    """Mini ResNet, as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.pool1 = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2_x = nn.Sequential(
            Bottleneck(8, 4, 4, stride=1),
            Bottleneck(16, 4, 4, stride=1),
        )
        self.conv3_x = nn.Sequential(
            Bottleneck(16, 8, 2, stride=2),
            Bottleneck(16, 8, 2, stride=1),
        )
        self.fc = nn.Linear(16, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(self.bn1(x))
        x = self.pool1(x)
        x = self.conv2_x[0](x)
        # conv2_x block 2 is skipped (ablation)
        x = self.conv3_x[0](x)
        x = self.conv3_x[1](x)
        x = silence(x, [1, 4], axis=1)  # ablation
        x = x.mean(dim=(2, 3))
        x = self.fc(x)  # logits; softmax gives the probabilities
        return x
