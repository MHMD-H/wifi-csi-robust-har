# Phase 5: predeclared cross-domain comparison protocol

Run from repository root with `python -m scripts.run_phase5_comparison`. The immutable experiment plan for this batch is `configs/phase5_comparison_v1.json`. Outputs are under ignored `outputs/phase5_comparison_v1/`; `run_plan.json` records the SHA-256 of the plan and the Phase 1 split manifest before training. All runs use 400-packet raw-derived windows, Phase 3 source-only scalar amplitude normalization, a three-class CNN, AdamW, 12 epochs, batch size 32, learning rate 0.001, weight decay 0.0001, CPU with four threads, and seeds 42/43/44. The target is never used to choose a method, checkpoint or normalization parameter.

| Variant | Input view | Source-train augmentation | CNN width |
| --- | --- | --- | ---: |
| `original` | Phase 3 original amplitude | none | 1 |
| `enhanced_median` | temporal-median residual | none | 1 |
| `fusion_median` | original + median residual, two channels | none | 1 |
| `original_aug` | original | replication-padded shift up to 10 packets and Gaussian noise std 0.02 in normalized units | 1 |
| `enhanced_rolling` | 25-packet rolling-mean residual | none | 1 |
| `fusion_rolling` | original + rolling residual, two channels | none | 1 |
| `original_wide` | original | none | 2 |

The baseline width-1 one-channel CNN has the same state-dictionary structure and parameter count as the Phase 4 original CNN. Fusion changes the first layer's channel count while keeping the remaining widths and training budget fixed. The wide model is an explicit capacity comparison, not a matched-capacity representation comparison. Temporal shifts and noise apply **only to source training batches**; validation and target inputs remain unaugmented. The shift replicates edge packets, avoiding wraparound. The rolling width and median transform were fixed in Phase 3, before target comparison.

The four directions are `LOS_to_NLOS`, `NLOS_to_LOS`, `BQ_to_PIFA`, and `PIFA_to_BQ`. For each transfer, the runner fits normalization and materializes source train/validation features, trains **all 21** variant-by-seed models, chooses each checkpoint by maximum source-validation macro-F1 (tie: minimum source-validation loss), and writes every `source_selected.pt` plus `source_selection.json`. **Only after those checkpoints exist** does it materialize target features, mask target labels in preprocessing, obtain frozen-model predictions, and read labels for final metrics. Source and target windows are identified by the Phase 1 manifest; source `b1` validation is a temporal holdout and is not recording-independent.

Each run stores selected epoch, full source history, source/target metrics, confusion matrix, per-target-domain metrics, model parameter count, training seconds, batched model-only inference time, and packet-boundary predictions. `summary.csv` and `summary.json` report mean and sample SD across three seeds; plots show target macro-F1 and mean per-class recall. Results in this plan are descriptive and will not be used to revise variants or select a winner for retesting on the same target data. One seed or one domain's favorable result is not evidence of a general improvement.

Known limits: the local raw-window split differs from published image splits, PNG provenance remains unknown, source no-presence validation reuses the only `b1` recording with an embargo, and domain-disjoint data need not imply independent participants or events. Target labels are reserved for final evaluation under each fixed run; no statistical significance claim follows from three seeds alone.
