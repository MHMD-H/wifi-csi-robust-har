# Phase 3: traceable original and motion-residual views

Run from the repository root:

```powershell
python -m scripts.run_phase3_preprocessing
python -m unittest discover -s tests -v
```

The configuration is `configs/phase3_preprocessing_v1.json`; split membership and zero-based, half-open packet boundaries are from `configs/wallhack_raw_splits_v1.json`. The runner writes source-fit statistics and verification to ignored `outputs/phase3_source_stats.json` and `outputs/phase3_verification.json`, with four source-train comparison figures under `outputs/phase3_*_source_views.png`. It does not write to `data/raw/` or add feature arrays to Git.

## Axis and parsing policy

`RawWindowReader` uses the existing CSV loader. Its 400 consecutive CSV rows form the **packet/time axis** (columns), in original file order, regardless of signed timestamp wraparound. From each packet's 256 (or, in four audited rows, 128) alternating CSI integers, the loader extracts 52 selected L-LTF subcarriers, indices 6–31 and 33–58. The result is `float32` amplitude `[52 subcarriers, 400 packets]` (or `[1, 52, 400]` for a model view). The test compares the first CSV packet to the first array column to check orientation.

The Phase 2 full-row audit located four 128-integer packets; all contain the selected 52 complex values and were accepted unchanged. The pipeline rejects absent, wrong-shape or nonfinite **selected** amplitudes and never replaces values with zero or a statistic. Other malformed CSI that the existing loader silently tolerates, a modified raw CSV, or a stale `.npy` cache would require re-audit and regeneration; this implementation does not certify such changed inputs. Windows are read by original CSV row index, not timestamp order. No PNGs from the bundled image splits are used for model views.

## Source-only normalization and transformations

For each transfer, `fit_source_normalizer` calls the reader **only** on windows whose role is `train` in the Phase 1 manifest. It accumulates a scalar mean and population standard deviation over all source-train amplitude values (float64 accumulation). Source validation and target rows never enter the fit. The fitted statistics include transfer name, source-train window count and a SHA-256 digest of the source window IDs and payload hashes. Each run records the split manifest SHA-256. The same fixed source mean/std is reused for validation and target transformation; no per-domain or target statistics are estimated.

| Transfer | Fitted source windows | Mean | Std |
| --- | ---: | ---: | ---: |
| LOS to NLOS | 708 | 12.374 | 4.118 |
| NLOS to LOS | 685 | 12.200 | 3.981 |
| BQ to PIFA | 698 | 12.293 | 4.022 |
| PIFA to BQ | 695 | 12.283 | 4.082 |

The untouched physical-amplitude array `A` is retained as `raw_amplitude`. The original model view is `(A - source_mean) / source_std`. The primary enhanced view is `(A - temporal_median(A, axis=packet)) / source_std`, computed separately for each of the 52 subcarriers. The comparison view subtracts a centered, reflected-edge 25-packet moving average (about 0.25 s at the nominal 100 Hz sampling frequency) and uses the **same** source standard deviation. The temporal median and rolling mean are deterministic transforms of each individual inference window, which is available in full at inference; neither aggregates across target windows, reads target labels, or fits dataset-level parameters. Residuals are signed; they are not clipped or stretched per image. These are distinct raw-derived views, not reconstructions of the supplied spectrogram PNGs.

`make_views` carries the domain, recording ID, source interval, split role and source label along with the arrays. It refuses the embargo gap. In a held-out target domain it returns `class_label=None`; the downstream evaluation stage must continue to keep target labels inaccessible until final evaluation. Its normalizer must match the selected transfer.

## Comparison and information-loss check

The four figures each show the first **source-train** window of class 0, 1 and 2 for one domain: original amplitude, temporal-median residual and rolling-mean residual. For LOS domains the source protocol is LOS to NLOS; for NLOS domains it is NLOS to LOS. Target-domain labels are not used to select or compare methods. Plot colors for the two residuals share a symmetric per-row range and the original is shown in raw amplitude units.

On these 12 source-train examples, the mean ratio of residual to raw temporal variance is **1.000** for median centering and **0.737** for the 25-packet rolling residual (range **0.375–0.964**). First-difference RMS ratios average **1.000** and **0.998**, respectively. Median centering necessarily retains temporal variance and first differences because it subtracts a time-constant value per subcarrier. Visual inspection shows the rolling subtraction weakens broader, slower activity patterns in several walking/waving examples, especially LOS/BQ; short transitions remain visible. Median centering is the predeclared primary enhancement because it retains those patterns, while the rolling method remains a documented comparison. **Neither diagnostic measures activity recognition performance.** Median centering itself removes per-window static amplitude, which may contain no-presence or location information; the original view is retained so later experiments can measure this tradeoff.

## Verification and limits

All four transfer fits use source training only. The runner checked both enhancements for **1,820** usable windows across the four domains: 461 LOS/BQ, 464 LOS/PIFA, 454 NLOS/BQ and 441 NLOS/PIFA under LOS to NLOS. The two omitted windows are the source `b1` temporal embargo gaps; target domains are transformed without exposing their labels. Every checked original/enhanced view was finite and had shape `[1,52,400]`, with recording IDs and packet bounds preserved. Twelve source examples were regenerated twice and matched bit for bit for raw, original and both enhancement methods. Unit tests also inject nonfinite input, wrong transfer statistics and a target-label access attempt during fitting.

The representative diagnostics are deliberately descriptive and source-only. They cannot establish that either enhancement helps generalization. The Phase 1 no-presence temporal validation remains dependent on one recording per domain, and supplied PNG provenance remains unresolved. Future training must use the saved source stats and enforce these roles; this phase does not implement or evaluate a classifier.
