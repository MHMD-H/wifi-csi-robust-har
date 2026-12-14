"""One scalar amplitude normalization fitted solely on source train windows."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from ..data.splits import role_for_window, window_key


@dataclass(frozen=True)
class SourceNormalizer:
    mean: float
    std: float
    transfer: str
    source_train_windows: int
    source_train_values: int
    source_keys_sha256: str

    def transform(self, array: np.ndarray) -> np.ndarray:
        values = np.asarray(array, dtype=np.float32)
        if values.shape != (52, 400) or not np.isfinite(values).all():
            raise ValueError("Normalization requires finite [52, 400] amplitudes")
        if not np.isfinite(self.mean) or not np.isfinite(self.std) or self.std <= 0:
            raise ValueError("Invalid fitted source statistics")
        result = (values.astype(np.float64) - self.mean) / self.std
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite normalized values")
        return result.astype(np.float32)

    def to_dict(self) -> dict:
        return asdict(self)


def fit_source_normalizer(manifest: dict, transfer: str,
                          read_amplitude: Callable[[dict], np.ndarray]) -> SourceNormalizer:
    """Filter by role before reading any window; never load target or source val."""
    if transfer not in manifest["transfers"]:
        raise ValueError(f"Unknown transfer {transfer}")
    total = total_sq = 0.0
    values = windows = 0
    keys_hash = hashlib.sha256()
    for row in manifest["windows"]:
        if role_for_window(manifest, transfer, row) != "train":
            continue
        sample = np.asarray(read_amplitude(row), dtype=np.float32)
        if sample.shape != (52, 400) or not np.isfinite(sample).all():
            raise ValueError(f"Invalid source train window: {window_key(row)}")
        total += float(np.sum(sample, dtype=np.float64))
        total_sq += float(np.sum(np.square(sample, dtype=np.float64), dtype=np.float64))
        values += sample.size
        windows += 1
        keys_hash.update((window_key(row) + ":" + row["content_sha256"] + "\n").encode())
    if values == 0:
        raise ValueError("No source training windows")
    mean = total / values
    variance = max(0.0, total_sq / values - mean**2)
    std = float(np.sqrt(variance))
    if not np.isfinite(std) or std <= 1e-12:
        raise ValueError("Source train variance is zero or invalid")
    return SourceNormalizer(mean, std, transfer, windows, values, keys_hash.hexdigest())
