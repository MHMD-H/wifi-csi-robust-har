"""Fit source-only statistics, verify raw windows, compare views and save plots."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.wifi_csi_har.data.splits import TRANSFERS, assign_splits, role_for_window, window_key
from src.wifi_csi_har.preprocessing.csi_images import RawWindowReader, make_views
from src.wifi_csi_har.preprocessing.enhancement import enhance_amplitude
from src.wifi_csi_har.preprocessing.normalization import fit_source_normalizer


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/phase3_preprocessing_v1.json"
OUTPUT = ROOT / "outputs"


def metrics(raw: np.ndarray, residual: np.ndarray) -> dict:
    raw_var = float(np.mean(np.var(raw, axis=1, dtype=np.float64)))
    residual_var = float(np.mean(np.var(residual, axis=1, dtype=np.float64)))
    raw_diff = float(np.sqrt(np.mean(np.diff(raw, axis=1).astype(np.float64) ** 2)))
    residual_diff = float(np.sqrt(np.mean(np.diff(residual, axis=1).astype(np.float64) ** 2)))
    return {"temporal_variance_ratio": residual_var / raw_var if raw_var else None,
            "first_difference_rms_ratio": residual_diff / raw_diff if raw_diff else None,
            "median_absolute_residual_baseline":
                float(np.median(np.abs(np.median(residual, axis=1))))}


def plot_domain(domain, rows, manifest, transfer, stats, reader, config):
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), constrained_layout=True)
    diagnostics = []
    for cls in (0, 1, 2):
        row = rows[cls]
        primary = make_views(row, manifest, transfer, stats, reader,
                             method=config["primary_enhancement"])
        alternative = enhance_amplitude(primary.raw_amplitude,
                                         config["comparison_enhancement"],
                                         width=config["rolling_width_packets"])
        diagnostics.append({"domain": domain, "class": cls, "window_key": primary.window_key,
                            "primary": metrics(primary.raw_amplitude,
                                               primary.enhanced[0] * stats.std),
                            "comparison": metrics(primary.raw_amplitude, alternative)})
        raw = primary.raw_amplitude
        raw_range = (float(np.percentile(raw, 1)), float(np.percentile(raw, 99)))
        residual_limit = max(1e-6, float(np.percentile(
            np.abs(np.concatenate([primary.enhanced[0] * stats.std, alternative], axis=1)), 99)))
        for column, (data, title, cmap, lo, hi) in enumerate((
            (raw, "Original amplitude", "viridis", *raw_range),
            (primary.enhanced[0] * stats.std, "Temporal median residual", "coolwarm",
             -residual_limit, residual_limit),
            (alternative, "25-packet rolling residual", "coolwarm",
             -residual_limit, residual_limit),
        )):
            ax = axes[cls, column]
            image = ax.imshow(data, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi)
            ax.set(title=f"Class {cls}: {title}", xlabel="Packet index within 400",
                   ylabel="Selected L-LTF subcarrier")
            fig.colorbar(image, ax=ax, shrink=0.7)
    path = OUTPUT / f"phase3_{domain.replace('/', '_')}_source_views.png"
    fig.suptitle(f"{domain}: source-train examples only; raw units shown", fontsize=14)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return diagnostics, str(path.relative_to(ROOT))


def main():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    manifest_path = ROOT / config["split_manifest"]
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    expected_transfers = {name: {"source_domains": sorted(source),
                                 "target_domains": sorted(target),
                                 "target_role": "final_evaluation_only"}
                          for name, (source, target) in TRANSFERS.items()}
    if manifest["transfers"] != expected_transfers or \
            manifest["source_validation_membership"] != assign_splits(manifest["windows"]):
        raise ValueError("Split membership or transfer roles changed")
    if manifest["window_size"] != config["raw_window_size_packets"] or \
            manifest["stride"] != config["raw_window_stride_packets"]:
        raise ValueError("Config differs from split manifest")
    OUTPUT.mkdir(exist_ok=True)
    reader = RawWindowReader()
    normalizers = {transfer: fit_source_normalizer(manifest, transfer, reader)
                   for transfer in manifest["transfers"]}
    # A target must never enter fitting, even if its label is present in manifest.
    for transfer, stats in normalizers.items():
        expected = sum(role_for_window(manifest, transfer, row) == "train"
                       for row in manifest["windows"])
        if stats.source_train_windows != expected:
            raise ValueError(f"Fitting role mismatch: {transfer}")
    stats_path = OUTPUT / "phase3_source_stats.json"
    stats_path.write_text(json.dumps({"split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                                      "preprocessing_config": str(CONFIG_PATH.relative_to(ROOT)),
                                      "normalizers": {name: stats.to_dict() for name, stats in normalizers.items()}},
                                     indent=2) + "\n", encoding="utf-8")
    print("Source-only fit window counts:", {k: v.source_train_windows for k, v in normalizers.items()},
          flush=True)

    # All four domains; a single transfer's target rows have masked labels.
    reference_transfer = "LOS_to_NLOS"
    processed = Counter()
    for row in manifest["windows"]:
        role = role_for_window(manifest, reference_transfer, row)
        if role == "gap":
            continue
        pair = make_views(row, manifest, reference_transfer, normalizers[reference_transfer], reader,
                          method=config["primary_enhancement"])
        if pair.original.shape != (1, 52, 400) or pair.enhanced.shape != (1, 52, 400) or \
                not np.isfinite(pair.original).all() or not np.isfinite(pair.enhanced).all():
            raise ValueError(f"Invalid views: {window_key(row)}")
        alternative = enhance_amplitude(pair.raw_amplitude, config["comparison_enhancement"],
                                         width=config["rolling_width_packets"])
        if alternative.shape != (52, 400) or not np.isfinite(alternative).all():
            raise ValueError(f"Invalid comparison enhancement: {window_key(row)}")
        if pair.start_packet != row["start_packet"] or pair.end_packet != row["end_packet"] or \
                pair.recording_id != row["recording_id"] or pair.window_key != window_key(row):
            raise ValueError("View lost raw provenance")
        if role == "target_final_evaluation_only" and pair.class_label is not None:
            raise ValueError("Target class label exposed in preprocessing")
        processed[row["domain"]] += 1

    # For plots, each domain is explicitly a *source* in its own transfer.
    diagnostics, figures, deterministic = [], [], 0
    for domain in ("LOS/BQ", "LOS/PIFA", "NLOS/BQ", "NLOS/PIFA"):
        transfer = "LOS_to_NLOS" if domain.startswith("LOS/") else "NLOS_to_LOS"
        representatives = {cls: next(row for row in manifest["windows"]
                                     if row["domain"] == domain and row["class"] == cls and
                                     role_for_window(manifest, transfer, row) == "train")
                           for cls in (0, 1, 2)}
        local, path = plot_domain(domain, representatives, manifest, transfer,
                                  normalizers[transfer], reader, config)
        diagnostics.extend(local)
        figures.append(path)
        for row in representatives.values():
            first = make_views(row, manifest, transfer, normalizers[transfer], reader)
            second = make_views(row, manifest, transfer, normalizers[transfer], reader)
            if not np.array_equal(first.original, second.original) or \
                    not np.array_equal(first.enhanced, second.enhanced) or \
                    not np.array_equal(first.raw_amplitude, second.raw_amplitude):
                raise ValueError(f"Nondeterministic window: {window_key(row)}")
            alt_first = enhance_amplitude(first.raw_amplitude, config["comparison_enhancement"],
                                          width=config["rolling_width_packets"])
            alt_second = enhance_amplitude(second.raw_amplitude, config["comparison_enhancement"],
                                           width=config["rolling_width_packets"])
            if not np.array_equal(alt_first, alt_second):
                raise ValueError(f"Nondeterministic comparison: {window_key(row)}")
            deterministic += 1
    result = {"config": str(CONFIG_PATH.relative_to(ROOT)),
              "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
              "source_train_windows_by_transfer": {name: item.source_train_windows
                                                    for name, item in normalizers.items()},
              "checked_views_by_domain": dict(processed),
              "comparison_enhancement_checked_windows": sum(processed.values()),
              "determinism_repeated_windows": deterministic, "figures": figures,
              "source_train_diagnostics": diagnostics,
              "note": "Diagnostics describe signal retention, not classification accuracy."}
    (OUTPUT / "phase3_verification.json").write_text(json.dumps(result, indent=2) + "\n",
                                                      encoding="utf-8")
    print("Verified views:", dict(processed), "deterministic examples:", deterministic, flush=True)
    print("Figures:", figures, flush=True)


if __name__ == "__main__":
    main()
