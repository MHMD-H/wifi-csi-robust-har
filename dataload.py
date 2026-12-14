"""Compatibility import for existing code using ``from dataload import WallhackDataset``."""

from src.wifi_csi_har.data.loading import (
    WallhackDataset,
    WallhackSpectrogramDataset,
    list_recordings,
)

__all__ = ["WallhackDataset", "WallhackSpectrogramDataset", "list_recordings"]
