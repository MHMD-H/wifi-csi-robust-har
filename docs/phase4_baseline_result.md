# Phase 4: original-view CNN baseline, LOS to NLOS

## Exact run and artifacts

From the repository root:

```powershell
python -m scripts.train_phase4_baseline
python -m unittest discover -s tests -v
```

The fixed run configuration is `configs/phase4_baseline_los_to_nlos.json`. Results are in ignored `outputs/phase4_baseline_los_to_nlos_seed42/`: `source_selected.pt`, `metrics.json`, `final_target_predictions.csv`, and `final_confusion_matrix.png`. The metrics file contains all 12 epoch records, model parameters, timings, the exact configuration, split-manifest SHA-256, preprocessing normalizer, source/target recording IDs, and paths. Individual packet boundaries and class/split membership are in the referenced `configs/wallhack_raw_splits_v1.json`; the target prediction CSV repeats boundaries for every evaluated sample. The runner refits normalization from source training only, so these artifacts can be recreated without precomputed Phase 3 outputs.

The model is a 22,771-parameter CNN with three strided convolution/GroupNorm/ReLU blocks, adaptive average pooling, and a small classifier. It takes only the **original** Phase 3 view `(raw_amplitude - source_mean) / source_std`, shape `[1, 52, 400]`. Seed 42, 12 epochs, AdamW learning rate 0.001, weight decay 0.0001, batch size 32, deterministic PyTorch algorithms, four CPU threads and no target-driven tuning were used. This is a first baseline, not an optimized result.

## Leakage boundary

For `LOS_to_NLOS`, the sources are `LOS/BQ` and `LOS/PIFA`; both NLOS antenna domains are held out. There were **708** source training windows, **217** source validation windows, and **895** target final windows. Activity source validation holds out `w5`/`ww5` recordings; no-presence validation comes from the sole `b1` recording per source domain with the Phase 1 temporal embargo. The script reads and fits only source training arrays for normalization. It selects the checkpoint by maximum source-validation macro-F1, breaking ties with smaller source-validation loss. It **saves that checkpoint before loading target features**. `make_views` masks target labels; the script reads target true labels only after the frozen checkpoint produces final target predictions. No target statistic, metric or label selects a checkpoint, epoch or method.

The selected checkpoint was **epoch 8**, with source-validation accuracy **0.6912**, macro-F1 **0.6469**, and balanced accuracy **0.6530**. The no-presence source-validation recall was **1.000**; this validation class shares `b1` recordings with training and must not be presented as recording-independent evidence.

## One held-out target evaluation

| Metric | NLOS final result |
| --- | ---: |
| Accuracy | 0.3497 |
| Macro-F1 | 0.3164 |
| Balanced accuracy | 0.3472 |
| Class 0 recall: no presence | 0.0956 (28/293) |
| Class 1 recall: walking | 0.3667 (110/300) |
| Class 2 recall: walking + arm waving | 0.5795 (175/302) |

Rows are true classes 0/1/2; columns are predicted classes 0/1/2:

| True / predicted | 0 | 1 | 2 |
| --- | ---: | ---: | ---: |
| 0 | 28 | 36 | 229 |
| 1 | 14 | 110 | 176 |
| 2 | 7 | 120 | 175 |

The target model frequently predicts class 2 for no-presence and walking windows. In particular, class 0 recall drops from perfect on the source temporal validation to **9.6%** on NLOS. This is consistent with a strong domain shift and/or the source validation limitation, but those causes cannot be separated from one run. No representation improvement is claimed. Published results use different local/published image counts and potentially different splits; numerical comparison would be misleading without matching protocols.

## Cost and verification

On the available CPU (`torch 2.13.0+cpu`), the measured run took **29.62 s** in total, including raw loading and figure/metric output. Source normalization fit took **3.85 s**, source feature materialization **6.35 s**, training including per-epoch source validation **4.25 s**, target feature materialization **4.78 s**, and model-only target inference **0.074 s** over 895 windows (**0.083 ms/window**). These are wall-clock measurements from this machine, not general latency guarantees; the per-window figure excludes CSV I/O/preprocessing, and target inference was batched.

The recorded final prediction CSV has **895 unique recording/packet windows**, exclusively in `NLOS/BQ` and `NLOS/PIFA`. Recomputing its confusion matrix, accuracy and macro-F1 reproduced the saved result exactly. The split-manifest SHA-256 matches the file currently in the repository. All 14 unit tests pass, including fixed-label metric behavior and model output shape. The checkpoint, metrics, predictions and plot remain outside Git under `outputs/`.

## Remaining limitations

Only one seed and one transfer direction are measured in Phase 4. No confidence interval, augmentation, enhancement, fusion or cross-transfer comparison is available yet; those are Phase 5 tasks. The single no-presence source recording per domain makes source validation weaker than a fully recording-independent design. The four short CSI rows, unknown provenance of supplied PNG splits, possible synchronized events across domains, local-vs-published count mismatch and mutable loader caches remain documented data risks. Later work must avoid interpreting this run as a paper-comparable benchmark.
