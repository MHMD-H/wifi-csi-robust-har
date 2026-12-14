"""Matching CNN family for one-view and two-channel fusion comparisons."""

import torch
from torch import nn


class CSIConvNet(nn.Module):
    """Phase 4 architecture with configurable input channels and width."""

    def __init__(self, in_channels: int = 1, width: int = 1, num_classes: int = 3):
        super().__init__()
        if in_channels not in (1, 2) or width not in (1, 2):
            raise ValueError("Expected one/two views and width 1/2")
        a, b, c = 8 * width, 16 * width, 32 * width
        self.in_channels = in_channels
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, a, kernel_size=5, stride=(2, 4), padding=2),
            nn.GroupNorm(2 * width, a), nn.ReLU(inplace=True),
            nn.Conv2d(a, b, kernel_size=3, stride=(2, 4), padding=1),
            nn.GroupNorm(4 * width, b), nn.ReLU(inplace=True),
            nn.Conv2d(b, c, kernel_size=3, stride=(2, 2), padding=1),
            nn.GroupNorm(4 * width, c), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(c * 2 * 4, 64 * width),
                                        nn.ReLU(inplace=True), nn.Linear(64 * width, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (self.in_channels, 52, 400):
            raise ValueError(f"Expected [batch,{self.in_channels},52,400]")
        return self.classifier(self.features(x))
