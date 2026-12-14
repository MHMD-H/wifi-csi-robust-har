"""Traceable original and enhanced views of nonoverlapping raw CSV windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..data.loading import WallhackDataset
from ..data.splits import WINDOW_SIZE, role_for_window, window_key
from .enhancement import enhance_amplitude
from .normalization import SourceNormalizer


@dataclass(frozen=True)
class ViewPair:
    window_key: str
    domain: str
    recording_id: str
    start_packet: int
    end_packet: int
    role: str
    class_label: int | None
    raw_amplitude: np.ndarray
    original: np.ndarray
    enhanced: np.ndarray
    method: str


class RawWindowReader:
    """Keep only the most recently read recording in memory; use ignored cache."""

    def __init__(self):
        self._path = None
        self._dataset = None

    def __call__(self, row: dict) -> np.ndarray:
        if row["source_csv"] != row["recording_id"] + ".csv":
            raise ValueError("Source CSV does not match recording ID")
        start, end = row["start_packet"], row["end_packet"]
        if start < 0 or start % WINDOW_SIZE or end - start != WINDOW_SIZE:
            raise ValueError(f"Invalid packet interval: {window_key(row)}")
        if self._path != row["source_csv"]:
            self._dataset = WallhackDataset(row["source_csv"], window_size=WINDOW_SIZE,
                                             stride=WINDOW_SIZE)
            self._path = row["source_csv"]
        window, _loader_label = self._dataset[start // WINDOW_SIZE]
        amplitude = np.asarray(window[0], dtype=np.float32)
        if amplitude.shape != (52, 400) or not np.isfinite(amplitude).all():
            raise ValueError(f"Missing or nonfinite selected CSI: {window_key(row)}")
        return amplitude.copy()


def make_views(row: dict, manifest: dict, transfer: str, normalizer: SourceNormalizer,
               reader: RawWindowReader, *, method: str = "median_center",
               rolling_width: int = 25) -> ViewPair:
    """Source labels are retained; target labels are masked until final evaluation."""
    if normalizer.transfer != transfer:
        raise ValueError("Fitted statistics belong to a different transfer")
    role = role_for_window(manifest, transfer, row)
    if role == "gap":
        raise ValueError("Embargoed windows are not experimental samples")
    amplitude = reader(row)
    original = normalizer.transform(amplitude)[np.newaxis]
    residual = enhance_amplitude(amplitude, method, width=rolling_width)
    enhanced = (residual.astype(np.float64) / normalizer.std).astype(np.float32)[np.newaxis]
    if not np.isfinite(enhanced).all():
        raise ValueError("Nonfinite enhanced view")
    return ViewPair(window_key(row), row["domain"], row["recording_id"],
                    row["start_packet"], row["end_packet"], role,
                    None if role == "target_final_evaluation_only" else row["class"],
                    amplitude, original, enhanced, method)
