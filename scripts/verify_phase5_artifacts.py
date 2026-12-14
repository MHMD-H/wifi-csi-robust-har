"""Recompute saved final metrics and check all predeclared run artifacts."""

import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch

from src.wifi_csi_har.data.splits import TRANSFERS, role_for_window, window_key
from src.wifi_csi_har.evaluation.metrics import classification_metrics

ROOT = Path(__file__).resolve().parents[1]


def verify():
    cfg_bytes = (ROOT / "configs/phase5_comparison_v1.json").read_bytes()
    cfg = json.loads(cfg_bytes)
    output = ROOT / cfg["output_dir"]
    plan = json.loads((output / "run_plan.json").read_text())
    manifest_bytes = (ROOT / cfg["split_manifest"]).read_bytes()
    manifest = json.loads(manifest_bytes)
    assert plan["config_sha256"] == hashlib.sha256(cfg_bytes).hexdigest()
    assert plan["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()
    summary = json.loads((output / "summary.json").read_text())["rows"]
    assert len(summary) == len(cfg["transfers"]) * len(cfg["variants"])
    verified = 0
    for transfer in cfg["transfers"]:
        target = {window_key(row): row for row in manifest["windows"]
                  if role_for_window(manifest, transfer, row) == "target_final_evaluation_only"}
        for variant in cfg["variants"]:
            results = []
            for seed in cfg["seeds"]:
                path = output / transfer / f"{variant['name']}_seed{seed}"
                source = json.loads((path / "source_selection.json").read_text())
                run = json.loads((path / "metrics.json").read_text())
                checkpoint = torch.load(path / "source_selected.pt", map_location="cpu",
                                        weights_only=True)
                assert checkpoint["epoch"] == run["selection"]["best_epoch"]
                history = run["selection"]["history"]
                best = max(history, key=lambda item: (item["source_validation_macro_f1"],
                                                      -item["source_validation_loss"]))
                assert best["epoch"] == checkpoint["epoch"]
                assert run["config_sha256"] == plan["config_sha256"]
                assert run["manifest_sha256"] == plan["manifest_sha256"]
                assert source["source_counts"] == run["source_counts"]
                assert source["selection"] == run["selection"]
                assert all(recording.rsplit("/", 1)[0] in TRANSFERS[transfer][0]
                           for recording in run["source_train_recordings"])
                assert all(recording.rsplit("/", 1)[0] in TRANSFERS[transfer][0]
                           for recording in run["source_validation_recordings"])
                assert all(recording.rsplit("/", 1)[0] in TRANSFERS[transfer][1]
                           for recording in run["target_recordings"])
                with (path / "final_predictions.csv").open(newline="", encoding="utf-8") as stream:
                    predictions = list(csv.DictReader(stream))
                keys = [f"{row['recording_id']}:{row['start_packet']}:{row['end_packet']}"
                        for row in predictions]
                assert len(keys) == len(set(keys)) == len(target) == run["target_counts"]
                assert set(keys) == set(target)
                assert all(row["role"] == "target_final_evaluation_only" and
                           row["domain"] in TRANSFERS[transfer][1] for row in predictions)
                truth = [int(row["true_class"]) for row in predictions]
                assert all(actual == target[key]["class"] for key, actual in zip(keys, truth))
                recomputed = classification_metrics(truth,
                                                    [int(row["predicted_class"]) for row in predictions])
                assert recomputed == run["target_final"]
                results.append(run)
                verified += 1
            aggregate = next(row for row in summary if row["transfer"] == transfer and
                             row["variant"] == variant["name"])
            values = [run["target_final"]["macro_f1"] for run in results]
            assert abs(aggregate["macro_f1_mean"] - statistics.mean(values)) < 1e-12
            assert abs(aggregate["macro_f1_sd"] - statistics.stdev(values)) < 1e-12
    assert verified == 84
    print("Verified",verified,"checkpoints, histories, target prediction files, metrics and summary rows")


if __name__ == "__main__":
    verify()
