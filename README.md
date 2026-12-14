# Wi-Fi CSI-Based Human Activity Recognition

Research project for cross-domain generalization on Wallhack1.8k. The proposed dual-view motion enhancement is an experimental hypothesis, not an established result.

## Project layout

- `data/raw/`: original recordings and any supplied images; ignored by Git.
- `data/processed/`: derived images and caches; ignored by Git.
- `src/wifi_csi_har/data/`: loading, validation, and recording-level splits.
- `src/wifi_csi_har/preprocessing/`: image construction, normalization, and enhancement.
- `src/wifi_csi_har/models/`: baseline and dual-view models.
- `src/wifi_csi_har/training/`: training and source-validation checkpoints.
- `src/wifi_csi_har/evaluation/`: held-out domain evaluation and error analysis.
- `notebooks/`: exploratory analysis; `scripts/`: reproducible entry points.
- `configs/`: experiment configurations and split identifiers.
- `outputs/`: checkpoints, metrics, and figures; ignored by Git.
- `docs/`: dataset notes, experiment protocol, and manuscript draft.

The raw and supplied-PNG loaders, Phase 1 split generator, Phase 2 dataset validation, Phase 3 raw-window preprocessing, Phase 4 original-view baseline, and Phase 5 cross-domain comparisons are implemented. Phase 6 contains a traceable university report and manuscript draft; this is not a peer-reviewed publication.

## Existing loader

The Wallhack1.8k files live in `data/raw/wallhack1.8k/`. For raw CSI, pass the scenario, antenna system, and recording name relative to that directory:

```python
from dataload import WallhackDataset, WallhackSpectrogramDataset, list_recordings

recordings = list_recordings("LOS", "BQ")  # b1.csv, w1.csv ... ww5.csv
raw = WallhackDataset("LOS/BQ/w1.csv", window_size=400, stride=400)
image, label = raw[0]  # (1, 52, 400), walking = 1

supplied = WallhackSpectrogramDataset("LOS", "BQ", "train")
image, label = supplied[0]  # (1, 52, 400), class 0/1/2
```

The legacy `from dataload import WallhackDataset` import continues to work, including `opt.ws` if provided. The raw loader also accepts `raw/wallhack1.8k/LOS/BQ/w1.csv` or a full path inside the dataset directory. A bare `w1.csv` is ambiguous because it exists in all four domains. The first raw load parses CSI and caches its 52 complex L-LTF subcarriers in `data/processed/wallhack1.8k/<scenario>/<antenna>/`; later loads reuse the cache. The image loader reads the supplied PNGs and `trainLabels.csv`, `validationLabels.csv`, or `testLabels.csv` in the same domain. Both loaders return unnormalized features/images as `float32` (PNG values scaled to 0–1); experiment-specific normalization must be fitted on source training data only. Data and caches are excluded from Git. The supplied PNG-to-packet relationship is unresolved; use the Phase 1 raw-window manifest for experiments.

## Evaluation rule

Phase 1 established [a raw-window protocol](docs/phase1_provenance_and_splits.md) and a metadata-only manifest at `configs/wallhack_raw_splits_v1.json`. Regenerate it with `python -m scripts.generate_phase1_splits`. Supplied PNG provenance is not demonstrated, so their published image splits are for inspection only. The protocol splits activity recordings by recording, uses an embargoed temporal holdout for the sole no-presence recording in each source domain, and holds target domains for final evaluation only.

Split activity windows by original recording; the only no-presence recording per domain requires embargoed temporal source validation. Keep target-domain labels out of training and checkpoint selection. Record seeds, split identifiers, preprocessing settings, and model configurations for every experiment.

## Dataset audit

See [the Phase 2 report](docs/phase2_dataset_audit.md) and the executed [exploration notebook](notebooks/01_dataset_exploration.ipynb). Recheck this local data with `python -m scripts.audit_dataset`, then verify every loader item with `python -m scripts.verify_loaders`. The audit checks all 737,281 raw packets, 1,822 physical PNGs, and 1,818 labeled PNGs. It identifies three signed timestamp wrap candidates and four 128-integer CSI payloads among the otherwise 256-integer rows. The dataset creators' Zenodo description states 1,806 spectrograms; the local image count differs, and the reason is not established. No raw files are modified.

## Raw-window preprocessing

See [the Phase 3 protocol and visual diagnostics](docs/phase3_preprocessing.md). Run `python -m scripts.run_phase3_preprocessing` to fit one source-train normalization per cross-domain transfer, produce traceable original and temporal-residual views, check both enhancement methods, and save comparison figures under ignored `outputs/`. The pipeline preserves unenhanced raw amplitude, masks target labels before final evaluation, and never fits statistics on target or source validation windows.

## Original-view baseline

Run `python -m scripts.train_phase4_baseline` to reproduce the source-selected `LOS_to_NLOS` CNN run. See [the Phase 4 result](docs/phase4_baseline_result.md) for the fixed configuration, held-out target metrics and limitations. The saved model and per-window final predictions are under ignored `outputs/phase4_baseline_los_to_nlos_seed42/`. This one run does not establish cross-domain robustness or an enhancement benefit.

## Cross-domain comparison

Run `python -m scripts.run_phase5_comparison` for the fixed four-direction, seven-variant, three-seed comparison and `python -m scripts.verify_phase5_artifacts` to verify all 84 checkpoints, histories, prediction files and aggregates. See [the Phase 5 protocol](docs/phase5_experiment_protocol.md) and [the Phase 5 results](docs/phase5_results.md). The ignored `outputs/phase5_comparison_v1/` directory contains individual run evidence, `summary.csv`, `summary.json` and two figures. Median enhancement improved mean target macro-F1 over original in all four tested transfers, while fusion, rolling enhancement, conventional augmentation and added capacity had mixed outcomes. These are descriptive results on the raw-derived split with the documented provenance and source-validation limitations.

## Research report and manuscript draft

Read the [Phase 6 primary-source review](docs/phase6_primary_sources.md), [university analysis and traceability report](docs/phase6_analysis_and_traceability.md), and [manuscript draft](docs/phase6_manuscript_draft.md). Run `python -m scripts.verify_phase6_manuscript` to recompute saved run metrics, check the paper's 28 result rows, 12 core per-class recall rows, four split rows and links to all 84 runs. The manuscript describes measured outcomes and failures; it does not claim that the supplied PNG splits are leakage-free or that its scores are directly comparable with the publisher's distinct image protocol.
