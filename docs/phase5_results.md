# Phase 5 cross-domain comparison

## Protocol and traceability

This is the fixed, descriptive comparison in [the Phase 5 protocol](phase5_experiment_protocol.md). It uses the Phase 1 raw-derived, nonoverlapping 400-packet window manifest, source-only normalization, 12-epoch budgets, three seeds (42, 43, 44), and source-validation macro-F1 for checkpoint selection. All 21 source-selected checkpoints for each direction were written before target labels were read for that direction's final evaluation. The four target domains are final evaluation data, and the supplied PNG image splits are not used.

Run `python -m scripts.run_phase5_comparison` from the repository root to reproduce the comparison. `configs/phase5_comparison_v1.json` fixes all variants and directions; `outputs/phase5_comparison_v1/run_plan.json` stores config and split-manifest SHA-256 values. Each of the 84 run directories contains `source_selected.pt`, `source_selection.json`, `metrics.json`, and packet-boundary `final_predictions.csv`. `summary.json` and `summary.csv` contain all 28 aggregates, with links to the three constituent runs; two PNG plots show macro-F1 and per-class recall. Outputs are ignored by Git. Run `python -m scripts.verify_phase5_artifacts` to check all saved artifacts and recompute the target metrics from predictions.

The completion record reports 84 runs, 28 aggregate rows and 799.44 s wall time on the local CPU. Configuration SHA-256: `dc48ae410744f4b84eba7a14b3dd9b696c9ee86a65db5d6166a05c2089d745c2`; split-manifest SHA-256: `3f542c36c3edc7c2e0454310ea8eb6dfad920df526d7ecc203616133095d1972`.

## Final target results

Values are mean ± sample SD across the three seeds. Both columns are fractions. The table reports all predeclared conditions, including unfavorable results.

| Transfer | Variant | Macro-F1 | Accuracy |
| --- | --- | ---: | ---: |
| LOS→NLOS | `original` | 0.315 ± 0.057 | 0.366 ± 0.046 |
| LOS→NLOS | `enhanced_median` | 0.432 ± 0.069 | 0.498 ± 0.046 |
| LOS→NLOS | `fusion_median` | 0.502 ± 0.076 | 0.544 ± 0.077 |
| LOS→NLOS | `original_aug` | 0.280 ± 0.019 | 0.351 ± 0.004 |
| LOS→NLOS | `enhanced_rolling` | 0.369 ± 0.022 | 0.437 ± 0.012 |
| LOS→NLOS | `fusion_rolling` | 0.342 ± 0.087 | 0.383 ± 0.065 |
| LOS→NLOS | `original_wide` | 0.337 ± 0.104 | 0.372 ± 0.065 |
| NLOS→LOS | `original` | 0.340 ± 0.119 | 0.402 ± 0.098 |
| NLOS→LOS | `enhanced_median` | 0.537 ± 0.091 | 0.540 ± 0.093 |
| NLOS→LOS | `fusion_median` | 0.580 ± 0.048 | 0.593 ± 0.057 |
| NLOS→LOS | `original_aug` | 0.348 ± 0.086 | 0.409 ± 0.075 |
| NLOS→LOS | `enhanced_rolling` | 0.414 ± 0.038 | 0.426 ± 0.026 |
| NLOS→LOS | `fusion_rolling` | 0.415 ± 0.119 | 0.429 ± 0.073 |
| NLOS→LOS | `original_wide` | 0.365 ± 0.130 | 0.399 ± 0.073 |
| BQ→PIFA | `original` | 0.299 ± 0.117 | 0.370 ± 0.056 |
| BQ→PIFA | `enhanced_median` | 0.622 ± 0.015 | 0.632 ± 0.020 |
| BQ→PIFA | `fusion_median` | 0.593 ± 0.011 | 0.639 ± 0.008 |
| BQ→PIFA | `original_aug` | 0.244 ± 0.047 | 0.355 ± 0.031 |
| BQ→PIFA | `enhanced_rolling` | 0.468 ± 0.044 | 0.488 ± 0.053 |
| BQ→PIFA | `fusion_rolling` | 0.496 ± 0.064 | 0.529 ± 0.028 |
| BQ→PIFA | `original_wide` | 0.408 ± 0.141 | 0.439 ± 0.100 |
| PIFA→BQ | `original` | 0.248 ± 0.029 | 0.337 ± 0.005 |
| PIFA→BQ | `enhanced_median` | 0.587 ± 0.058 | 0.614 ± 0.038 |
| PIFA→BQ | `fusion_median` | 0.645 ± 0.019 | 0.654 ± 0.015 |
| PIFA→BQ | `original_aug` | 0.332 ± 0.178 | 0.392 ± 0.105 |
| PIFA→BQ | `enhanced_rolling` | 0.495 ± 0.009 | 0.482 ± 0.009 |
| PIFA→BQ | `fusion_rolling` | 0.348 ± 0.147 | 0.398 ± 0.089 |
| PIFA→BQ | `original_wide` | 0.220 ± 0.030 | 0.334 ± 0.007 |

Across the four direction means, macro-F1 is 0.300 (`original`), 0.544 (`enhanced_median`), 0.580 (`fusion_median`), 0.301 (`original_aug`), 0.436 (`enhanced_rolling`), 0.400 (`fusion_rolling`), and 0.332 (`original_wide`). This unweighted direction average is descriptive, not a confidence interval or independent validation set. Median enhancement exceeds original macro-F1 in all four directions; median fusion exceeds median-only in three, but **falls below it on BQ→PIFA** (0.593 versus 0.622). Rolling fusion falls below rolling-only on LOS→NLOS and PIFA→BQ. Conventional shift/noise augmentation and a wider original model do not consistently improve cross-domain performance. The Phase 4 original seed-42 LOS→NLOS result is reproduced (macro-F1 0.316, accuracy 0.350).

## Error analysis

The following target recalls are means across seeds, ordered by class 0 (no presence), class 1 (walking), class 2 (walking and waving). Full confusion matrices, per-seed predictions, and the two individual target-domain metrics are in the saved run metrics and summary.

| Transfer | Variant | Class 0 | Class 1 | Class 2 |
| --- | --- | ---: | ---: | ---: |
| LOS→NLOS | `original` | 0.132 | 0.266 | 0.694 |
| LOS→NLOS | `enhanced_median` | 0.998 | 0.142 | 0.368 |
| LOS→NLOS | `fusion_median` | 0.777 | 0.208 | 0.652 |
| NLOS→LOS | `original` | 0.198 | 0.434 | 0.563 |
| NLOS→LOS | `enhanced_median` | 0.593 | 0.710 | 0.316 |
| NLOS→LOS | `fusion_median` | 0.795 | 0.784 | 0.206 |
| BQ→PIFA | `original` | 0.125 | 0.453 | 0.521 |
| BQ→PIFA | `enhanced_median` | 0.935 | 0.520 | 0.454 |
| BQ→PIFA | `fusion_median` | 0.978 | 0.122 | 0.843 |
| PIFA→BQ | `original` | 0.000 | 0.722 | 0.282 |
| PIFA→BQ | `enhanced_median` | 0.954 | 0.410 | 0.490 |
| PIFA→BQ | `fusion_median` | 0.895 | 0.402 | 0.670 |

The original model entirely misses class 0 in PIFA→BQ across these three seeds. Median enhancement generally recovers class 0 but can trade away activity recall; on LOS→NLOS it identifies nearly all no-presence windows while detecting only 14.2% of walking windows. Median fusion on BQ→PIFA confuses walking with walking-and-waving: 802 of 933 walking predictions aggregated over the three seeds fall into class 2. On NLOS→LOS, median fusion labels 743 of 936 walking-and-waving windows as walking across the three seeds. These are meaningful residual failures even where overall macro-F1 increases.

## Model size and cost

Original and enhanced-only models have 22,771 trainable parameters; two-channel fusion has 22,971 (+200, about 0.9%); the doubled-width original has 89,827 (about 3.9 times original). All use the same epoch budget, architecture family and source-validation rule. End-to-end batch training time depends on source set and concurrent machine load; the full per-variant means are in `summary.csv`. Model-only CPU inference means across the four transfers range from about 0.047 to 0.361 ms/window in this run and **exclude CSV parsing and preprocessing**. Those sub-millisecond timing differences are noisy and not a reliable speed ranking. Fusion also requires producing the residual view; its preprocessing cost is not represented by model-only inference timing. Each input contains 52 × 400 float32 samples per channel (about 83.2 KB for one channel, 166.4 KB for fusion, excluding overhead).

## Limits

- The local dataset does not provide reliable supplied-PNG-to-raw-packet provenance. These results are for generated raw windows, not supplied PNG splits.
- Each source domain has only one `b1` no-presence recording. Its source train/validation windows share a recording but have disjoint packet ranges and a full 400-packet embargo. This is weaker than independent recording validation for that class.
- Domain separation does not prove independence of participants, sessions or underlying events. The available metadata do not resolve that relationship.
- There are three random seeds on one fixed split, no independent external dataset, and only one predeclared augmentation setting and backbone family. Variability is visible but statistical significance and universal superiority are not established.
- Targets were consumed for the fixed final comparisons. Any later changes to variants or hyperparameters require a new independent evaluation source before claiming confirmatory gains.
