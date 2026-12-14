# Phase 6 university report and quantitative traceability

**Status:** Phase 6 documentation of completed experiments. The [manuscript draft](phase6_manuscript_draft.md) is a research report for review, not an accepted paper or evidence of universal method novelty. Literature scope and primary-source links are in [the source review](phase6_primary_sources.md).

## Research question and outcome

The local proposal asked whether preserving the original CSI amplitude alongside a motion-enhanced view improves transfer between unseen LOS/NLOS and BQ/PIFA acquisition conditions. In the implemented experiment, enhancement is median subtraction across each 400-packet window per subcarrier; fusion stacks that signed residual with the original source-normalized amplitude. Under the four fixed target transfers, median-only has higher mean target macro-F1 than original in all four; fusion adds to median-only in three directions and **reduces** macro-F1 on BQ→PIFA. Class-level errors remain substantial. This is an observed result on a specific dataset, preprocessing and split, rather than a claim of a newly invented technique or general domain invariance.

The four-direction unweighted means are `original=0.300`, `enhanced_median=0.544`, `fusion_median=0.580`, `original_aug=0.301`, `enhanced_rolling=0.436`, `fusion_rolling=0.400`, and `original_wide=0.332`. These summaries do not make the four directions statistically independent. See [Phase 5 results](phase5_results.md) for all 28 mean±SD macro-F1 and accuracy cells, 12 core per-class recall rows, confusion examples and negative ablations.

![Target macro-F1 across four transfers and seven conditions](../outputs/phase5_comparison_v1/target_macro_f1_comparison.png)

![Target recall by class across the same runs](../outputs/phase5_comparison_v1/per_class_target_recall.png)

The figures are generated from `summary.json` and are intentionally under ignored `outputs/`; regenerate rather than checking them into Git. Error bars are three-seed sample SD, not uncertainty across new sites, subjects or sessions.

## What each number means

| Claim or object | Primary local evidence | Independent check |
| --- | --- | --- |
| 737,281 raw packets, 44 CSVs, 1,822 physical PNGs, 1,818 labeled PNGs and four short CSI rows | `docs/phase2_dataset_audit.md`, ignored `outputs/phase2_*` audit artifacts | `python -m scripts.audit_dataset` and `python -m scripts.verify_loaders`; local extracted copy differs from the Zenodo 1,806 published image count. |
| 1,822 nonoverlapping raw windows, recording IDs, packet bounds, hashes and role/class counts | `configs/wallhack_raw_splits_v1.json`, `docs/phase1_provenance_and_splits.md` | `python -m scripts.generate_phase1_splits`; the manifest verifier checks overlap, duplicates and source/target roles. |
| Source-only normalization and signed residual definitions | `configs/phase3_preprocessing_v1.json`, `src/wifi_csi_har/preprocessing/` and `docs/phase3_preprocessing.md` | `python -m scripts.run_phase3_preprocessing`; no target array contributes to fitted mean/std. |
| Seven variants, four transfers, three seeds, 12 epochs, model/training settings | `configs/phase5_comparison_v1.json`, `outputs/phase5_comparison_v1/run_plan.json` | Config SHA-256 `dc48ae410744f4b84eba7a14b3dd9b696c9ee86a65db5d6166a05c2089d745c2`; manifest SHA-256 `3f542c36c3edc7c2e0454310ea8eb6dfad920df526d7ecc203616133095d1972`. |
| Checkpoint selection and source histories | `outputs/phase5_comparison_v1/<transfer>/<variant>_seed<seed>/source_selection.json` and `source_selected.pt` | `python -m scripts.verify_phase5_artifacts` checks best source-validation epoch and checkpoint metadata for all 84. |
| Target accuracy, macro-F1, balanced accuracy, recall, F1 and confusion | Each run's `final_predictions.csv` and `metrics.json` | The same verifier recomputes each saved metric from packet-boundary predictions and checks membership in the target-only role. |
| 28 mean±SD table rows and model/training/inference cost | `outputs/phase5_comparison_v1/summary.csv`, `summary.json` (each row lists three run `metrics.json` paths) | `python -m scripts.verify_phase6_manuscript` checks every manuscript result row, core recall row, split row and the 84 run links. |
| 799.44 s total Phase 5 CPU wall time; 84 runs | `outputs/phase5_comparison_v1/completion.json` | The manuscript verifier checks hashes and run/row counts; timings vary by machine and do not include a deployment benchmark. |

The saved `run_plan.json` hash was recorded before training; the script writes all 21 source-selected checkpoints for a transfer before reading target features/labels for its final scoring. The same held-out target domains were used to **report** all fixed conditions. Results cannot be recycled as an untouched validation set for choosing new variants. The check script validates saved artifacts and the manuscript, not any new experiment.

## Split and failure interpretation

| Transfer | Source train / validation / gap / target windows | Most visible outcome |
| --- | --- | --- |
| LOS→NLOS | 708 / 217 / 2 / 895 | Median-only class-0 recall 0.998 but walking recall 0.142; fusion partially restores activity recall. |
| NLOS→LOS | 685 / 208 / 2 / 927 | Fusion mean macro-F1 0.580; class-2 recall only 0.206, and 743/936 class-2 examples are called walking across three runs. |
| BQ→PIFA | 698 / 216 / 2 / 906 | Median-only macro-F1 0.622 exceeds fusion 0.593; fusion confuses 802/933 walking examples with class 2 across three runs. |
| PIFA→BQ | 695 / 209 / 2 / 916 | Original class-0 recall 0; fusion macro-F1 0.645, with walking recall only 0.402. |

Totals describe a transfer-specific source/target partition of the same 1,822 raw windows. The target label counts and per-target-domain detail are in the manifest and each `metrics.json`. The qualitative language above reports observations; it does not identify a causal mechanism for those errors.

## Computational costs and constraints

Single-view CNN: 22,771 parameters; two-view fusion: 22,971; wide original: 89,827. Model-only batched CPU inference averages in the saved 28 summary rows span roughly 0.047–0.361 ms/window, excluding CSV I/O and view construction. The residual/fusion preprocessing time is not included in that model-only measurement, so the variation is **not** an end-to-end speed comparison. All variants have the same 12-epoch budget, but source-validation-selected epoch can differ. The main configuration comparison controls architecture widths except for the +200 fusion input parameters; the wide original condition explicitly tests more capacity.

The source no-presence class has one `b1` recording in each domain. Source training and validation share that recording with a one-window, 400-packet gap; downstream leakage from autocorrelation or recording identity cannot be ruled out. Participant/event dependence across source/target domains is also undocumented. Generated windows avoid known packet overlap, but image provenance is unresolved and the published PNG split is never claimed leakage-free. The local archive checksum is unverified. Three seeds on one fixed split, one augmentation recipe and one backbone family do not give a statistical significance test or external replication.

## Reproduction from this repository

Use the available local raw files in `data/raw/wallhack1.8k/` (read-only). From repository root:

```powershell
python -m scripts.audit_dataset
python -m scripts.generate_phase1_splits
python -m scripts.run_phase3_preprocessing
python -m scripts.run_phase5_comparison
python -m scripts.verify_phase5_artifacts
python -m scripts.verify_phase6_manuscript
python -m pytest -q
```

`run_phase5_comparison` retrains and overwrites ignored results, so use the two verification commands first when auditing the existing run. Re-running on a different raw extraction, PyTorch version or CPU may change hashes, floating-point behavior or wall-clock times. The recorded run used local CPU PyTorch `2.13.0+cpu`; `requirements.txt` pins `torch==2.5.1`, so a strict environment recreation should resolve that version mismatch before treating an independently rerun result as bitwise identical. All generated/large artifacts belong under ignored `outputs/` and `data/processed/`; original `data/raw/` is not changed.
