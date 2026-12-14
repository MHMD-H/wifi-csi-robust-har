"""Protocol invariants, including deliberate leakage injections."""

import copy
import json
import unittest
from pathlib import Path

from src.wifi_csi_har.data.splits import validate_manifest, verify, window_key, role_for_window


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(Path("configs/wallhack_raw_splits_v1.json").read_text())

    def test_saved_manifest(self):
        result = validate_manifest(self.manifest)
        self.assertEqual(result["recordings"], 44)
        self.assertEqual(result["duplicate_payload_windows"], 0)

    def test_overlap_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        row = next(row for row in manifest["windows"] if row["recording_id"] == "LOS/BQ/w1")
        other = dict(row, start_packet=row["start_packet"] + 1,
                     end_packet=row["end_packet"] + 1, content_sha256="different")
        manifest["windows"].append(other)
        manifest["source_validation_membership"][window_key(other)] = "train"
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            verify(manifest["windows"], manifest["source_validation_membership"])

    def test_duplicate_payload_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["windows"][1]["content_sha256"] = manifest["windows"][0]["content_sha256"]
        with self.assertRaisesRegex(ValueError, "Duplicated raw packet"):
            validate_manifest(manifest)

    def test_target_role_change_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["transfers"]["LOS_to_NLOS"]["target_domains"] = ["LOS/BQ"]
        with self.assertRaisesRegex(ValueError, "Target domains or roles"):
            validate_manifest(manifest)

    def test_target_rows_are_final_only(self):
        row = next(row for row in self.manifest["windows"] if row["domain"] == "NLOS/BQ")
        self.assertEqual(role_for_window(self.manifest, "LOS_to_NLOS", row),
                         "target_final_evaluation_only")
        self.assertEqual(role_for_window(self.manifest, "NLOS_to_LOS", row),
                         self.manifest["source_validation_membership"][window_key(row)])

    def test_shared_activity_recording_is_rejected(self):
        manifest = copy.deepcopy(self.manifest)
        row = next(row for row in manifest["windows"] if row["recording_id"] == "LOS/BQ/w1")
        manifest["source_validation_membership"][window_key(row)] = "validation"
        with self.assertRaisesRegex(ValueError, "Recording shared"):
            verify(manifest["windows"], manifest["source_validation_membership"])


if __name__ == "__main__":
    unittest.main()
