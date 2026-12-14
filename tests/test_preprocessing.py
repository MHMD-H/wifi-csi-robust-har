"""Check source-only fitting, signal behavior, shape and target-label masking."""

import copy
import csv
import json
import unittest
from pathlib import Path

import numpy as np

from src.wifi_csi_har.data.loading import DATASET_DIR, SUBCARRIER_INDICES
from src.wifi_csi_har.preprocessing.csi_images import RawWindowReader, make_views
from src.wifi_csi_har.preprocessing.enhancement import enhance_amplitude
from src.wifi_csi_har.preprocessing.normalization import (
    SourceNormalizer, fit_source_normalizer,
)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.raw = (10 + np.arange(400, dtype=np.float32)[None, :] * 0.01 +
                    np.arange(52, dtype=np.float32)[:, None] * 0.05)
        self.train = {"domain": "LOS/BQ", "recording_id": "LOS/BQ/w1",
                      "source_csv": "LOS/BQ/w1.csv", "class": 1, "start_packet": 0,
                      "end_packet": 400, "content_sha256": "a"}
        self.target = {"domain": "NLOS/BQ", "recording_id": "NLOS/BQ/w1",
                       "source_csv": "NLOS/BQ/w1.csv", "class": 2,
                       "start_packet": 0, "end_packet": 400, "content_sha256": "b"}
        self.manifest = {"windows": [self.train, self.target],
                         "transfers": {"LOS_to_NLOS": {"source_domains": ["LOS/BQ"],
                                                        "target_domains": ["NLOS/BQ"]}},
                         "source_validation_membership": {"LOS/BQ/w1:0:400": "train",
                                                          "NLOS/BQ/w1:0:400": "train"}}

    def test_fit_does_not_read_target_or_validation(self):
        val = dict(self.train, start_packet=400, end_packet=800, content_sha256="c")
        manifest = copy.deepcopy(self.manifest)
        manifest["windows"].insert(1, val)
        manifest["source_validation_membership"]["LOS/BQ/w1:400:800"] = "validation"
        touched = []

        def reader(row):
            touched.append(row["source_csv"] + ":" + str(row["start_packet"]))
            if row is not manifest["windows"][0]:
                raise AssertionError("Validation/target window was read")
            return self.raw

        stats = fit_source_normalizer(manifest, "LOS_to_NLOS", reader)
        self.assertEqual(touched, ["LOS/BQ/w1.csv:0"])
        self.assertEqual(stats.source_train_windows, 1)
        self.assertAlmostEqual(stats.mean, float(self.raw.mean(dtype=np.float64)))

    def test_views_are_deterministic_and_target_label_masked(self):
        stats = SourceNormalizer(10.0, 2.0, "LOS_to_NLOS", 1, self.raw.size, "hash")
        source = make_views(self.train, self.manifest, "LOS_to_NLOS", stats,
                            lambda row: self.raw.copy())
        target = make_views(self.target, self.manifest, "LOS_to_NLOS", stats,
                            lambda row: self.raw.copy())
        self.assertEqual(source.class_label, 1)
        self.assertIsNone(target.class_label)
        self.assertEqual(source.original.shape, (1, 52, 400))
        self.assertEqual(source.enhanced.shape, (1, 52, 400))
        self.assertTrue(np.isfinite(source.enhanced).all())
        np.testing.assert_array_equal(source.raw_amplitude, self.raw)
        np.testing.assert_array_equal(source.enhanced, target.enhanced)

    def test_temporal_median_preserves_differences_and_rolling_removes_constant(self):
        centered = enhance_amplitude(self.raw, "median_center")
        np.testing.assert_allclose(np.diff(centered, axis=1), np.diff(self.raw, axis=1),
                                   atol=1e-6)
        np.testing.assert_allclose(np.median(centered, axis=1), 0, atol=1e-6)
        constant = np.full((52, 400), 15, dtype=np.float32)
        np.testing.assert_allclose(enhance_amplitude(constant, "rolling_mean", width=25), 0)

    def test_nonfinite_and_wrong_transfer_rejected(self):
        bad = self.raw.copy()
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            enhance_amplitude(bad, "median_center")
        wrong = SourceNormalizer(0, 1, "NLOS_to_LOS", 1, 1, "hash")
        with self.assertRaisesRegex(ValueError, "different transfer"):
            make_views(self.train, self.manifest, "LOS_to_NLOS", wrong,
                       lambda row: self.raw.copy())

    def test_real_raw_axes_match_packet_and_subcarrier(self):
        manifest = json.loads(Path("configs/wallhack_raw_splits_v1.json").read_text())
        row = next(r for r in manifest["windows"] if r["recording_id"] == "LOS/BQ/w1"
                   and r["start_packet"] == 0)
        array = RawWindowReader()(row)
        with (DATASET_DIR / row["source_csv"]).open(newline="", encoding="utf-8") as stream:
            packet = next(csv.DictReader(stream))
        samples = np.fromstring(packet["data"][1:-1], sep=",", dtype=np.int16)
        first = np.abs(samples[2 * SUBCARRIER_INDICES + 1].astype(np.float32) +
                       1j * samples[2 * SUBCARRIER_INDICES].astype(np.float32))
        self.assertEqual(array.shape, (52, 400))
        np.testing.assert_allclose(array[:, 0], first, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
