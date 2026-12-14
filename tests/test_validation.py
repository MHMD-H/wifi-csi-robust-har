"""Check that exhaustive audit reports malformed CSI and timestamp boundaries."""

import csv
import tempfile
import unittest
from pathlib import Path

from src.wifi_csi_har.data.validation import audit_recording


class AuditTests(unittest.TestCase):
    def test_reversal_and_malformed_csi(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "w1.csv"
            good = "[" + ",".join(["0"] * 256) + "]"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["class", "local_timestamp", "data"])
                writer.writerow([1, 2147483647, good])
                writer.writerow([1, -2147483648, good])
                writer.writerow([2, -2147483647, "[1,2]"])
            report = audit_recording(path, "LOS/BQ")
        self.assertEqual(report["packets"], 3)
        self.assertEqual(report["issues"], {"timestamp_reversals": 1,
                                            "class_mismatches": 1, "malformed_csi_rows": 1})
        self.assertEqual(report["reversals"][0]["packet_after"], 1)


if __name__ == "__main__":
    unittest.main()
