"""Source-selected original-view CNN; target used once after checkpoint freeze."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.wifi_csi_har.data.splits import TRANSFERS, assign_splits, role_for_window, window_key
from src.wifi_csi_har.evaluation.analysis import save_confusion_matrix
from src.wifi_csi_har.evaluation.metrics import classification_metrics
from src.wifi_csi_har.models.baseline import OriginalViewCNN
from src.wifi_csi_har.preprocessing.csi_images import RawWindowReader, make_views
from src.wifi_csi_har.preprocessing.normalization import fit_source_normalizer
from src.wifi_csi_har.training.trainer import predict, train_source


ROOT = Path(__file__).resolve().parents[1]


def load_source(manifest, transfer, stats, reader, role):
    rows = [row for row in manifest["windows"] if role_for_window(manifest, transfer, row) == role]
    views = [make_views(row, manifest, transfer, stats, reader) for row in rows]
    if not all(view.role == role and view.class_label is not None for view in views):
        raise ValueError("Source role or label mismatch")
    return rows, np.stack([view.original for view in views]), \
        np.asarray([view.class_label for view in views], dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path("configs/phase4_baseline_los_to_nlos.json"))
    args = parser.parse_args()
    config_path = args.config.resolve()
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    if config["view"] != "original" or config["model"] != "OriginalViewCNN" or \
            config["num_classes"] != 3 or config["device"] != "cpu":
        raise ValueError("Phase 4 runner supports original-view CPU three-class CNN only")
    preprocessing = json.loads((ROOT / config["preprocessing_config"]).read_text())
    if preprocessing["split_manifest"] != config["split_manifest"]:
        raise ValueError("Preprocessing split mismatch")
    manifest_path = ROOT / config["split_manifest"]
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    transfer = config["transfer"]
    expected = {name: {"source_domains": sorted(source), "target_domains": sorted(target),
                       "target_role": "final_evaluation_only"}
                for name, (source, target) in TRANSFERS.items()}
    if transfer not in expected or manifest["transfers"] != expected or \
            manifest["source_validation_membership"] != assign_splits(manifest["windows"]):
        raise ValueError("Unrecognized or modified source/target split")
    output = ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    reader = RawWindowReader()
    pipeline_start = time.perf_counter()
    source_fit_start = time.perf_counter()
    stats = fit_source_normalizer(manifest, transfer, reader)
    fit_seconds = time.perf_counter() - source_fit_start
    source_start = time.perf_counter()
    train_rows, train_x, train_y = load_source(manifest, transfer, stats, reader, "train")
    val_rows, val_x, val_y = load_source(manifest, transfer, stats, reader, "validation")
    source_materialization_seconds = time.perf_counter() - source_start
    print("source train/validation",len(train_y),len(val_y),"fit seconds",round(fit_seconds,2), flush=True)
    model, training = train_source(train_x, train_y, val_x, val_y, config)
    # Save checkpoint before target arrays/labels are read. No target-based selection.
    checkpoint = output / "source_selected.pt"
    torch.save({"state_dict": model.state_dict(), "selected_epoch": training["best_epoch"],
                "transfer": transfer, "view": "original", "normalizer": stats.to_dict(),
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "config_sha256": hashlib.sha256(config_bytes).hexdigest()}, checkpoint)
    best = torch.load(checkpoint, map_location=config["device"], weights_only=True)
    model = OriginalViewCNN().to(config["device"])
    model.load_state_dict(best["state_dict"])
    val_pred, val_infer_seconds = predict(model, val_x, batch_size=config["batch_size"],
                                          device=config["device"])
    source_metrics = classification_metrics(val_y, val_pred)
    print("source validation macro-F1",round(source_metrics["macro_f1"],4),
          "best epoch",training["best_epoch"],flush=True)

    # Target feature loading begins only after the selected checkpoint is saved.
    target_start = time.perf_counter()
    target_rows = [row for row in manifest["windows"]
                   if role_for_window(manifest, transfer, row) == "target_final_evaluation_only"]
    target_views = [make_views(row, manifest, transfer, stats, reader) for row in target_rows]
    if not all(view.class_label is None and view.role == "target_final_evaluation_only"
               for view in target_views):
        raise ValueError("Target label was exposed before final evaluation")
    target_x = np.stack([view.original for view in target_views])
    target_materialization_seconds = time.perf_counter() - target_start
    target_pred, target_infer_seconds = predict(model, target_x, batch_size=config["batch_size"],
                                                device=config["device"])
    # This is the one final target evaluation; no later tuning or checkpoint change.
    target_true = np.asarray([row["class"] for row in target_rows], dtype=np.int64)
    target_metrics = classification_metrics(target_true, target_pred)
    with (output / "final_target_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["domain", "recording_id", "start_packet", "end_packet", "true_class",
                         "predicted_class", "role"])
        for row, true, predicted in zip(target_rows, target_true, target_pred):
            writer.writerow([row["domain"], row["recording_id"], row["start_packet"],
                             row["end_packet"], int(true), int(predicted),
                             "target_final_evaluation_only"])
    save_confusion_matrix(target_metrics["confusion_matrix"], output / "final_confusion_matrix.png")
    result = {
        "protocol": "Phase 1 raw windows; source validation selects checkpoint; target final once",
        "transfer": transfer, "source_domains": expected[transfer]["source_domains"],
        "target_domains": expected[transfer]["target_domains"],
        "config": config, "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "split_manifest_path": config["split_manifest"],
        "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "preprocessing_config": config["preprocessing_config"], "normalizer": stats.to_dict(),
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
        "source_train_recordings": sorted({row["recording_id"] for row in train_rows}),
        "source_validation_recordings": sorted({row["recording_id"] for row in val_rows}),
        "target_recordings": sorted({row["recording_id"] for row in target_rows}),
        "counts": {"source_train": len(train_rows), "source_validation": len(val_rows),
                   "target_final": len(target_rows)},
        "checkpoint_selection": training,
        "source_validation": source_metrics, "target_final": target_metrics,
        "timing_seconds": {"source_normalization_fit": fit_seconds,
                           "source_feature_materialization": source_materialization_seconds,
                           "training_including_source_validation": training["training_seconds"],
                           "source_validation_model_inference": val_infer_seconds,
                           "target_feature_materialization": target_materialization_seconds,
                           "target_model_inference": target_infer_seconds,
                           "target_model_milliseconds_per_window": target_infer_seconds / len(target_rows) * 1000,
                           "total_pipeline": time.perf_counter() - pipeline_start},
        "paths": {"checkpoint": str(checkpoint.relative_to(ROOT)),
                  "predictions": str((output / "final_target_predictions.csv").relative_to(ROOT)),
                  "confusion_matrix": str((output / "final_confusion_matrix.png").relative_to(ROOT))},
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("FINAL target metrics",json.dumps(target_metrics),flush=True)
    print("artifacts",output,flush=True)


if __name__ == "__main__":
    main()
