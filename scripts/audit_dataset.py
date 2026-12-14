"""Run exhaustive read-only audit; write compact report under ignored outputs."""

import argparse
import json
from pathlib import Path

from src.wifi_csi_har.data.validation import audit_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/phase2_dataset_audit.json"))
    args = parser.parse_args()
    report = audit_dataset()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["totals"], indent=2))
    print("Timestamp reversals:")
    for row in report["recordings"]:
        for reversal in row["reversals"]:
            print(row["domain"], row["recording"], reversal)
