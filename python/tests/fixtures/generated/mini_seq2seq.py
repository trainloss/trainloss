import math

import torch
import torch.nn.functional as F
from torch import nn


class MiniSequenceToSequence(nn.Module):
    """Mini sequence to sequence, as described in TrainLoss."""

    def __init__(self):
        super().__init__()
        self.source_embedding = nn.Embedding(50, 12)
        self.encoder_lstm = nn.LSTM(12, 16, num_layers=2, batch_first=True)
        self.target_embedding = nn.Embedding(40, 12)
        self.decoder_lstm = nn.LSTM(12, 16, num_layers=2, batch_first=True)
        self.softmax = nn.Linear(16, 40)

    def forward(self, source, target):
        x = self.source_embedding(source)
        x, state_encoder_lstm = self.encoder_lstm(x)
        x = self.target_embedding(target)
        x, _ = self.decoder_lstm(x, state_encoder_lstm)
        x = self.softmax(x)  # logits; softmax gives the probabilities
        return x
