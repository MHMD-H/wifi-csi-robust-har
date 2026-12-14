"""Predeclared four-transfer, seven-condition, three-seed source-selected study."""

import csv
import gc
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.wifi_csi_har.data.splits import TRANSFERS, assign_splits, role_for_window, window_key
from src.wifi_csi_har.evaluation.metrics import classification_metrics
from src.wifi_csi_har.models.dual_view import CSIConvNet
from src.wifi_csi_har.preprocessing.csi_images import RawWindowReader, make_views
from src.wifi_csi_har.preprocessing.enhancement import enhance_amplitude
from src.wifi_csi_har.preprocessing.normalization import fit_source_normalizer
from src.wifi_csi_har.training.augmentation import shift_and_noise
from src.wifi_csi_har.training.trainer import predict, train_source

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/phase5_comparison_v1.json"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def collect_views(rows, manifest, transfer, stats, reader, rolling_width):
    arrays = {key: [] for key in ("original", "median", "rolling")}
    for row in rows:
        views = make_views(row, manifest, transfer, stats, reader)
        arrays["original"].append(views.original)
        arrays["median"].append(views.enhanced)
        residual = enhance_amplitude(views.raw_amplitude, "rolling_mean", width=rolling_width)
        arrays["rolling"].append((residual.astype(np.float64) / stats.std).astype(np.float32)[None])
        if views.role == "target_final_evaluation_only" and views.class_label is not None:
            raise ValueError("Target label exposed before final evaluation")
    return {key: np.stack(value) for key, value in arrays.items()}


def select_view(arrays, view):
    if view in arrays:
        return arrays[view]
    if view == "fusion_median":
        return np.concatenate((arrays["original"], arrays["median"]), axis=1)
    if view == "fusion_rolling":
        return np.concatenate((arrays["original"], arrays["rolling"]), axis=1)
    raise ValueError(f"Unknown view: {view}")


def source_train_transfer(manifest, transfer, stats, reader, cfg, output, manifest_sha, config_sha):
    train_rows = [row for row in manifest["windows"] if role_for_window(manifest, transfer, row) == "train"]
    val_rows = [row for row in manifest["windows"] if role_for_window(manifest, transfer, row) == "validation"]
    train_arrays = collect_views(train_rows, manifest, transfer, stats, reader, cfg["rolling_width_packets"])
    val_arrays = collect_views(val_rows, manifest, transfer, stats, reader, cfg["rolling_width_packets"])
    train_y = np.asarray([row["class"] for row in train_rows], dtype=np.int64)
    val_y = np.asarray([row["class"] for row in val_rows], dtype=np.int64)
    selected = []
    for variant in cfg["variants"]:
        train_x = select_view(train_arrays, variant["view"])
        val_x = select_view(val_arrays, variant["view"])
        in_channels = train_x.shape[1]
        for seed in cfg["seeds"]:
            run_id = f"{variant['name']}_seed{seed}"
            run_dir = output / transfer / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            params = {"seed": seed, "device": cfg["device"], "torch_threads": cfg["torch_threads"],
                      "epochs": cfg["epochs"], "batch_size": cfg["batch_size"],
                      "learning_rate": cfg["learning_rate"], "weight_decay": cfg["weight_decay"],
                      "input_channels": in_channels, "verbose": False}
            factory = lambda: CSIConvNet(in_channels, variant["width"])
            aug = (lambda x: shift_and_noise(x, max_shift=cfg["augmentation"]["max_shift_packets"],
                                            noise_std=cfg["augmentation"]["noise_std_normalized"])) \
                if variant["augmentation"] else None
            model, training = train_source(train_x, train_y, val_x, val_y, params,
                                           model_factory=factory, augmentation=aug)
            checkpoint_path = run_dir / "source_selected.pt"
            torch.save({"state_dict": model.state_dict(), "epoch": training["best_epoch"],
                        "variant": variant, "transfer": transfer, "seed": seed,
                        "source_normalizer": stats.to_dict(), "manifest_sha256": manifest_sha,
                        "config_sha256": config_sha}, checkpoint_path)
            val_pred, val_infer_s = predict(model, val_x, batch_size=cfg["batch_size"],
                                             device=cfg["device"])
            source_metrics = classification_metrics(val_y, val_pred)
            source_record = {"transfer": transfer, "variant": variant, "seed": seed,
                             "checkpoint": str(checkpoint_path.relative_to(ROOT)).replace("\\", "/"),
                             "manifest_sha256": manifest_sha, "config_sha256": config_sha,
                             "source_normalizer": stats.to_dict(),
                             "source_train_recordings": sorted({row["recording_id"] for row in train_rows}),
                             "source_validation_recordings": sorted({row["recording_id"] for row in val_rows}),
                             "source_counts": {"train": len(train_rows), "validation": len(val_rows)},
                             "selection": training, "source_validation": source_metrics,
                             "source_val_model_inference_seconds": val_infer_s}
            write_json(run_dir / "source_selection.json", source_record)
            selected.append(source_record)
            print(f"source-selected {transfer} {run_id} epoch={training['best_epoch']} "
                  f"val_F1={source_metrics['macro_f1']:.3f}", flush=True)
            del model
    del train_arrays, val_arrays
    gc.collect()
    return selected


def evaluate_frozen_transfer(manifest, transfer, stats, reader, cfg, output, selected):
    # All 21 checkpoints for this transfer already exist before reading target arrays.
    if len(selected) != len(cfg["variants"]) * len(cfg["seeds"]):
        raise ValueError("Source selection is incomplete")
    target_rows = [row for row in manifest["windows"]
                   if role_for_window(manifest, transfer, row) == "target_final_evaluation_only"]
    start = time.perf_counter()
    target_arrays = collect_views(target_rows, manifest, transfer, stats, reader,
                                  cfg["rolling_width_packets"])
    target_prep_seconds = time.perf_counter() - start
    # Label access occurs only within this final-evaluation function.
    truth = np.asarray([row["class"] for row in target_rows], dtype=np.int64)
    results = []
    for record in selected:
        variant, seed = record["variant"], record["seed"]
        run_dir = output / transfer / f"{variant['name']}_seed{seed}"
        checkpoint = torch.load(ROOT / record["checkpoint"], map_location=cfg["device"],
                                weights_only=True)
        if checkpoint["config_sha256"] != record["config_sha256"] or \
                checkpoint["manifest_sha256"] != record["manifest_sha256"] or \
                checkpoint["epoch"] != record["selection"]["best_epoch"]:
            raise ValueError("Selected checkpoint provenance mismatch")
        target_x = select_view(target_arrays, variant["view"])
        model = CSIConvNet(target_x.shape[1], variant["width"]).to(cfg["device"])
        model.load_state_dict(checkpoint["state_dict"])
        predictions, inference_s = predict(model, target_x, batch_size=cfg["batch_size"],
                                            device=cfg["device"])
        final = classification_metrics(truth, predictions)
        by_domain = {}
        for domain in manifest["transfers"][transfer]["target_domains"]:
            indices = [i for i, row in enumerate(target_rows) if row["domain"] == domain]
            by_domain[domain] = classification_metrics(truth[indices], predictions[indices])
        with (run_dir / "final_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["domain", "recording_id", "start_packet", "end_packet",
                             "true_class", "predicted_class", "role"])
            for row, actual, predicted in zip(target_rows, truth, predictions):
                writer.writerow([row["domain"], row["recording_id"], row["start_packet"],
                                 row["end_packet"], int(actual), int(predicted),
                                 "target_final_evaluation_only"])
        run = {**record, "target_counts": len(target_rows), "target_recordings": sorted(
                       {row["recording_id"] for row in target_rows}),
               "target_final": final, "target_by_domain": by_domain,
               "target_materialization_seconds_shared": target_prep_seconds,
               "target_model_inference_seconds": inference_s,
               "target_model_milliseconds_per_window": 1000 * inference_s / len(target_rows),
               "paths": {"source_selection": str((run_dir / "source_selection.json").relative_to(ROOT)).replace("\\", "/"),
                         "checkpoint": record["checkpoint"],
                         "predictions": str((run_dir / "final_predictions.csv").relative_to(ROOT)).replace("\\", "/")}}
        write_json(run_dir / "metrics.json", run)
        results.append(run)
        print(f"FINAL {transfer} {variant['name']} seed={seed} "
              f"target_F1={final['macro_f1']:.3f} acc={final['accuracy']:.3f}", flush=True)
        del model
    del target_arrays
    gc.collect()
    return results


def summarize(runs, config, output):
    groups = defaultdict(list)
    for run in runs:
        groups[(run["transfer"], run["variant"]["name"])].append(run)
    summary = []
    for transfer in config["transfers"]:
        for variant in config["variants"]:
            batch = groups[(transfer, variant["name"])]
            if sorted(r["seed"] for r in batch) != sorted(config["seeds"]):
                raise ValueError("Missing a predeclared seed")
            metric = lambda field: [r["target_final"][field] for r in batch]
            confusion = np.sum([r["target_final"]["confusion_matrix"] for r in batch], axis=0)
            row = {"transfer": transfer, "variant": variant["name"], "seeds": config["seeds"],
                   "accuracy_mean": statistics.mean(metric("accuracy")),
                   "accuracy_sd": statistics.stdev(metric("accuracy")),
                   "macro_f1_mean": statistics.mean(metric("macro_f1")),
                   "macro_f1_sd": statistics.stdev(metric("macro_f1")),
                   "balanced_accuracy_mean": statistics.mean(metric("balanced_accuracy")),
                   "balanced_accuracy_sd": statistics.stdev(metric("balanced_accuracy")),
                   "per_class_recall_mean": {str(c): statistics.mean(
                       [r["target_final"]["per_class_recall"][str(c)] for r in batch])
                                             for c in (0, 1, 2)},
                   "confusion_matrix_sum": confusion.tolist(),
                   "parameters": batch[0]["selection"]["parameters"],
                   "train_seconds_mean": statistics.mean(
                       r["selection"]["training_seconds"] for r in batch),
                   "inference_ms_per_window_mean": statistics.mean(
                       r["target_model_milliseconds_per_window"] for r in batch),
                   "run_metrics": [str((output / transfer /
                                       f"{variant['name']}_seed{seed}" / "metrics.json").relative_to(ROOT)).replace("\\", "/")
                                   for seed in config["seeds"]]}
            summary.append(row)
    write_json(output / "summary.json", {"protocol": "predeclared comparisons; target final only",
                                         "rows": summary})
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        cols = ("transfer", "variant", "accuracy_mean", "accuracy_sd", "macro_f1_mean",
                "macro_f1_sd", "balanced_accuracy_mean", "balanced_accuracy_sd",
                "parameters", "train_seconds_mean", "inference_ms_per_window_mean")
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        writer.writerows({key: row[key] for key in cols} for row in summary)
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    for ax, transfer in zip(axes.flat, config["transfers"]):
        subset = [row for row in summary if row["transfer"] == transfer]
        ax.bar(range(len(subset)), [r["macro_f1_mean"] for r in subset],
               yerr=[r["macro_f1_sd"] for r in subset], capsize=3)
        ax.set(xticks=range(len(subset)), xticklabels=[r["variant"] for r in subset],
               ylim=(0, 1), ylabel="Target macro-F1 (mean ± SD, 3 seeds)", title=transfer)
        ax.tick_params(axis="x", rotation=35)
    fig.savefig(output / "target_macro_f1_comparison.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    for ax, transfer in zip(axes.flat, config["transfers"]):
        subset = [row for row in summary if row["transfer"] == transfer]
        matrix = np.asarray([[r["per_class_recall_mean"][str(c)] for c in (0, 1, 2)]
                             for r in subset])
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set(yticks=range(len(subset)), yticklabels=[r["variant"] for r in subset],
               xticks=(0, 1, 2), xticklabels=("No presence", "Walking", "Walking + waving"),
               title=transfer)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Mean target recall")
    fig.savefig(output / "per_class_target_recall.png", dpi=130)
    plt.close(fig)
    return summary


def main():
    config_bytes = CONFIG_PATH.read_bytes()
    cfg = json.loads(config_bytes)
    if cfg["transfers"] != list(TRANSFERS) or cfg["seeds"] != [42, 43, 44] or \
            cfg["device"] != "cpu" or len(cfg["variants"]) != 7:
        raise ValueError("Unexpected Phase 5 comparison plan")
    manifest_bytes = (ROOT / cfg["split_manifest"]).read_bytes()
    manifest = json.loads(manifest_bytes)
    expected = {k: {"source_domains": sorted(s), "target_domains": sorted(t),
                    "target_role": "final_evaluation_only"} for k, (s, t) in TRANSFERS.items()}
    if manifest["transfers"] != expected or \
            manifest["source_validation_membership"] != assign_splits(manifest["windows"]):
        raise ValueError("Split policy changed")
    phase3 = json.loads((ROOT / cfg["preprocessing_config"]).read_text())
    if phase3["split_manifest"] != cfg["split_manifest"] or \
            phase3["rolling_width_packets"] != cfg["rolling_width_packets"]:
        raise ValueError("Phase 3 preprocessing mismatch")
    config_sha = hashlib.sha256(config_bytes).hexdigest()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    output = ROOT / cfg["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run_plan.json", {"config": cfg, "config_sha256": config_sha,
                                          "manifest_sha256": manifest_sha,
                                          "preprocessing_config": cfg["preprocessing_config"],
                                          "status": "fixed before model training and target evaluation"})
    started = time.perf_counter()
    all_runs = []
    for transfer in cfg["transfers"]:
        reader = RawWindowReader()
        stats = fit_source_normalizer(manifest, transfer, reader)
        print("transfer",transfer,"source fit windows",stats.source_train_windows,flush=True)
        selected = source_train_transfer(manifest, transfer, stats, reader, cfg, output,
                                         manifest_sha, config_sha)
        all_runs.extend(evaluate_frozen_transfer(manifest, transfer, stats, reader, cfg,
                                                 output, selected))
        del reader, selected
        gc.collect()
    summary = summarize(all_runs, cfg, output)
    write_json(output / "completion.json", {"runs": len(all_runs), "rows": len(summary),
                                            "wall_seconds": time.perf_counter() - started,
                                            "config_sha256": config_sha,
                                            "manifest_sha256": manifest_sha})
    print("COMPLETE",len(all_runs),"runs; wall seconds",
          round(time.perf_counter() - started, 2),flush=True)


if __name__ == "__main__":
    main()
