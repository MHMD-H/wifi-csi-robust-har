"""Small original-amplitude-view three-class CNN."""

import torch
from torch import nn


class OriginalViewCNN(nn.Module):
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=5, stride=(2, 4), padding=2),
            nn.GroupNorm(2, 8), nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=3, stride=(2, 4), padding=1),
            nn.GroupNorm(4, 16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=(2, 2), padding=1),
            nn.GroupNorm(4, 32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(32 * 2 * 4, 64),
                                        nn.ReLU(inplace=True), nn.Linear(64, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (1, 52, 400):
            raise ValueError("Expected batch of [1,52,400] original amplitude views")
        return self.classifier(self.features(x))
