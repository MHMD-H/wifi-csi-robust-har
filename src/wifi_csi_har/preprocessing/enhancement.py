"""Deterministic temporal background suppression on [subcarrier, packet] arrays."""

from __future__ import annotations

import numpy as np


def enhance_amplitude(amplitude: np.ndarray, method: str, *, width: int = 25) -> np.ndarray:
    """Return signed motion residual; never mutate the original amplitude.

    `median_center` removes each subcarrier's constant temporal baseline while
    preserving its variance and first differences. `rolling_mean` subtracts a
    centered local baseline and can discard slow movement. Both are unfitted.
    """
    array = np.asarray(amplitude, dtype=np.float32)
    if array.ndim != 2 or array.shape != (52, 400) or not np.isfinite(array).all():
        raise ValueError("Expected a finite [52, 400] raw amplitude window")
    if method == "median_center":
        baseline = np.median(array, axis=1, keepdims=True)
    elif method == "rolling_mean":
        if width < 3 or width % 2 != 1 or width > array.shape[1]:
            raise ValueError("Rolling width must be odd and in [3, 400]")
        pad = width // 2
        padded = np.pad(array.astype(np.float64), ((0, 0), (pad, pad)), mode="reflect")
        cumulative = np.pad(np.cumsum(padded, axis=1), ((0, 0), (1, 0)))
        baseline = (cumulative[:, width:] - cumulative[:, :-width]) / width
    else:
        raise ValueError(f"Unknown enhancement: {method}")
    return (array - baseline).astype(np.float32)
