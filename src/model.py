import torch
from torch import nn


class PostureNet(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 32), nn.ReLU(), nn.Dropout(0.15), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)
