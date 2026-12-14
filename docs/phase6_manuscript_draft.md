# Structure-Preserving Dual-View CSI Amplitude Processing for Cross-Domain Human Activity Recognition: A Raw-Window Study

**Manuscript draft — 14 December 2026.** This is an internal university research draft, not a submitted or peer-reviewed paper. Author names and affiliations are intentionally left for the project team to confirm. All numerical results below refer to the local raw-derived protocol, not the publisher's supplied image splits. See the [quantitative traceability report](phase6_analysis_and_traceability.md).

## Abstract

Wi-Fi channel state information (CSI) reflects human motion but varies with line of sight and antenna configuration. We examine whether subtracting a per-subcarrier temporal background from raw CSI amplitude windows, alone or concatenated with the unchanged normalized amplitude view, helps three-class human activity recognition on unseen acquisition domains. We use 1,822 nonoverlapping 400-packet windows from 44 Wallhack1.8k CSV recordings. Four transfers hold out either both NLOS, both LOS, both PIFA, or both BQ domains. For each transfer we compare seven input/augmentation/capacity conditions with the same 12-epoch source-validation-selected CNN protocol over three seeds. Mean target macro-F1 for original amplitude versus median residual versus two-channel fusion is respectively 0.315/0.432/0.502 for LOS→NLOS, 0.340/0.537/0.580 for NLOS→LOS, 0.299/0.622/0.593 for BQ→PIFA, and 0.248/0.587/0.645 for PIFA→BQ. Median subtraction improves this metric over original amplitude on all four fixed transfers; fusion is worse than residual alone on BQ→PIFA. Some improved overall scores mask severe walking versus arm-waving confusion. The supplied PNGs cannot be mapped reliably to raw packet intervals; source no-presence validation shares its sole recording with training after an embargo. The results are descriptive for this dataset and split, with no claim of general superiority or a controlled numerical comparison with published protocols.

## 1. Introduction

CSI amplitude can be arranged as a subcarrier-by-time array and used for contactless activity classification. In Wallhack1.8k, measurements span line-of-sight (LOS) and through-wall non-line-of-sight (NLOS) sensing with a biquad (BQ) antenna and a printed inverted-F antenna with a plane reflector (PIFA). The dataset creators studied these configurations and collected three activity labels [1, 2, 4]. Changes in room propagation and sensing hardware plausibly affect static amplitude patterns along with motion patterns; this motivates testing background suppression on an explicitly held-out domain, rather than assuming within-domain validation predicts deployment performance.

The research question is: **Does a per-window temporal amplitude residual, and does concatenating that residual with the original amplitude, improve target macro-F1 under four fixed source-to-unseen-domain transfers on a recording-aware raw-window protocol?** The local [proposal](Research_Proposal_Formatted.docx) framed dual-view fusion as a hypothesis. We test it alongside a rolling-background variant, source-only shift/noise augmentation, and an increased-capacity original-view CNN. A positive result on one target domain does not establish domain-invariant features or a new algorithmic principle.

## 2. Related work

Strohmayer and Kampel introduced Wallhack1.8k for LOS/NLOS and BQ/PIFA activity recognition, including 52 L-LTF subcarrier amplitudes and 400-packet spectrograms [1, 4]. Their directional-antenna study used RGB-guided trimming and Hampel filtering before rendering published images, and trained EfficientNetV2-S models [1]. A second study used the same dataset for cross-scenario and cross-system data-augmentation ablations, considering circular rotations, resized crops, amplitude changes and contrast changes; the reported augmentation effects depended on direction and combination [2]. Those published images, model, augmentation operations, source/target definitions and training budgets differ from ours. Our shift/noise comparator is deliberately modest and does not reproduce their experiments.

Widar3.0 derives body-coordinate velocity profiles to reduce sensitivity to gesture domain changes [3]. That signal-level representation, multi-link geometry and gesture problem differ from a per-window amplitude background subtraction in this three-class dataset. Earlier work thus motivates evaluating motion-sensitive representations; it does not justify claiming that background suppression or multiple views were invented here. The narrow contribution of this draft is a traceable comparison of a simple residual and channel fusion under our stated leakage safeguards, including failures and provenance uncertainty.

## 3. Problem statement

Let an acquisition domain be a scenario/antenna pair in {LOS/BQ, LOS/PIFA, NLOS/BQ, NLOS/PIFA}. A labeled recording consists of sequential CSI packets and a class in {0: no presence, 1: walking, 2: walking plus arm waving}. We classify each 400-packet window while training on two source domains and evaluating once on the two disjoint target domains. The target-domain labels must not fit normalization, select a model, select an epoch, or set transform parameters. Source validation chooses a checkpoint. The outcome of interest is target macro-F1 with per-class errors, not merely source-validation accuracy.

## 4. Proposed methodology

### 4.1 Raw windows and views

From each packet's complex CSI we select 52 L-LTF subcarriers (indices 6–31 and 33–58) and take amplitude. A window is a finite array \(A\in\mathbb{R}^{52\times400}\), with packets in original CSV row order. Windows have stride 400 and half-open packet intervals \([400j,400(j+1))\); incomplete tails are omitted. Signed timestamp wraps do not reorder packets. The local raw data include four 128-integer CSI rows, which still contain all selected subcarriers; the reader rejects nonfinite selected values [5]. No supplied PNG image is used as a model input.

For transfer \(d\), a scalar \(\mu_d\) and population standard deviation \(\sigma_d>0\) are computed from **source-training amplitudes only**. The unchanged normalized view is

\[
X^{(o)}_{s,t}=(A_{s,t}-\mu_d)/\sigma_d.
\]

The primary per-subcarrier temporal-median residual is

\[
B_s=\operatorname{median}_{t=1}^{400}A_{s,t},\qquad
X^{(m)}_{s,t}=(A_{s,t}-B_s)/\sigma_d.
\]

For an ablation, \(X^{(r)}=(A-\operatorname{rollmean}_{25}(A))/\sigma_d\), with a centered 25-packet moving mean and reflected temporal edges. Fusion stacks \(X^{(o)}\) and \(X^{(m)}\) (or \(X^{(r)}\)) as two channels. The residuals are signed, with no per-target fit, clipping, learned enhancement or phase/velocity estimation. Median subtraction removes each subcarrier's window-constant level, so it retains its temporal variance and first differences but can remove useful static cues. Fusion makes the original view available to the classifier; it does not guarantee that the network will use it beneficially.

### 4.2 Classifier and controls

The original, median-only and rolling-only conditions use the same three-block strided Conv2d/GroupNorm/ReLU classifier, adaptive 2×4 average pooling, and two linear layers. Their input shape is 1×52×400 and they have 22,771 trainable parameters. The two-channel fusion keeps all widths unchanged and has 22,971 parameters; the extra 200 first-layer parameters mean this is a near-matched, **not exactly capacity-matched**, representation test. `original_wide` doubles convolutional widths, yielding 89,827 parameters. `original_aug` applies replication-padded random shifts up to ±10 packets and Gaussian noise with normalized standard deviation 0.02 only to source-training batches. It has the original architecture and no augmentation at validation or test. This augmentation is not the same as the publisher's image augmentation [2].

## 5. Experimental setup

### 5.1 Dataset provenance and split

The publisher reports 1,806 spectrograms [1, 2, 4]; this local extraction contains 737,281 raw packets in 44 CSV recordings, 1,822 physical PNGs, 1,818 labeled PNG rows, and exactly 1,822 complete raw-derived 400-packet windows [5]. Image IDs and labels do not provide recording IDs or packet intervals. Although the count of complete raw windows matches physical PNGs, a reliable per-image mapping, transform and overlap certificate is unavailable. The experiments use only raw-derived windows with recording ID, source CSV, class, packet start/end and payload hash. The dataset archive checksum was not authenticated against the published version [5]. Published-image accuracies are not directly comparable.

The source activity recordings `w1`–`w4` and `ww1`–`ww4` train; `w5` and `ww5` validate as entire recordings. Each domain has only one no-presence `b1` recording. Its first 70% of complete windows train, the next 400-packet window is discarded, and remaining windows validate temporally. This prevents packet overlap and gives a 400-packet embargo, but does **not** make no-presence validation recording-independent. Target domains are fully held out for final evaluation. The manifest verifier found zero repeated complete-window payload hashes, checked nonoverlap and role coverage; participants or simultaneous underlying events across domains remain unverified [5].

<!-- BEGIN PHASE6_SPLIT_TABLE -->
| Transfer | Source domains | Target domains | Source train | Source validation | Embargoed | Target final |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| LOS_to_NLOS | LOS/BQ, LOS/PIFA | NLOS/BQ, NLOS/PIFA | 708 | 217 | 2 | 895 |
| NLOS_to_LOS | NLOS/BQ, NLOS/PIFA | LOS/BQ, LOS/PIFA | 685 | 208 | 2 | 927 |
| BQ_to_PIFA | LOS/BQ, NLOS/BQ | LOS/PIFA, NLOS/PIFA | 698 | 216 | 2 | 906 |
| PIFA_to_BQ | LOS/PIFA, NLOS/PIFA | LOS/BQ, NLOS/BQ | 695 | 209 | 2 | 916 |
<!-- END PHASE6_SPLIT_TABLE -->

### 5.2 Training, selection, and metrics

The fixed plan uses seeds 42/43/44, 12 epochs, batch 32, AdamW learning rate 0.001, weight decay 0.0001, deterministic PyTorch algorithms and four CPU threads. Each run saves the epoch with greatest **source-validation macro-F1**, breaking ties by lower source-validation loss. For each transfer, all 21 variant/seed source checkpoints were saved before final target materialization/evaluation. Source-training values alone fit normalization; preprocessing masks target labels until final scoring. The target metrics were not used to revise variants or choose checkpoints. See [the protocol](phase5_experiment_protocol.md) for exact sequence [6].

For a confusion matrix \(C\), rows are true classes and columns predicted classes. Accuracy is \(\sum_i C_{ii}/\sum_{ij}C_{ij}\); class recall is \(C_{ii}/\sum_j C_{ij}\); balanced accuracy is the mean of three recalls. For each class, \(F1_i=2P_iR_i/(P_i+R_i)\), with zero when its denominator is zero; macro-F1 is the unweighted mean of the three class F1 values. Every target has all classes. We report mean and **sample** standard deviation over three seeds per transfer and condition, and inspect per-class confusion. The seeds do not create three independent datasets.

## 6. Results and discussion

### 6.1 Cross-domain comparisons

Each cell is mean ± sample SD across the three source-selected seeds on the held-out target. The two metrics are fractions. This table includes all 28 predeclared comparisons; the exact underlying values and per-run metrics are in `outputs/phase5_comparison_v1/summary.csv` and the 84 run directories [6].

<!-- BEGIN PHASE6_RESULT_TABLE -->
| Transfer | Variant | Target macro-F1 | Target accuracy |
| --- | --- | ---: | ---: |
| LOS_to_NLOS | `original` | 0.315 ± 0.057 | 0.366 ± 0.046 |
| LOS_to_NLOS | `enhanced_median` | 0.432 ± 0.069 | 0.498 ± 0.046 |
| LOS_to_NLOS | `fusion_median` | 0.502 ± 0.076 | 0.544 ± 0.077 |
| LOS_to_NLOS | `original_aug` | 0.280 ± 0.019 | 0.351 ± 0.004 |
| LOS_to_NLOS | `enhanced_rolling` | 0.369 ± 0.022 | 0.437 ± 0.012 |
| LOS_to_NLOS | `fusion_rolling` | 0.342 ± 0.087 | 0.383 ± 0.065 |
| LOS_to_NLOS | `original_wide` | 0.337 ± 0.104 | 0.372 ± 0.065 |
| NLOS_to_LOS | `original` | 0.340 ± 0.119 | 0.402 ± 0.098 |
| NLOS_to_LOS | `enhanced_median` | 0.537 ± 0.091 | 0.540 ± 0.093 |
| NLOS_to_LOS | `fusion_median` | 0.580 ± 0.048 | 0.593 ± 0.057 |
| NLOS_to_LOS | `original_aug` | 0.348 ± 0.086 | 0.409 ± 0.075 |
| NLOS_to_LOS | `enhanced_rolling` | 0.414 ± 0.038 | 0.426 ± 0.026 |
| NLOS_to_LOS | `fusion_rolling` | 0.415 ± 0.119 | 0.429 ± 0.073 |
| NLOS_to_LOS | `original_wide` | 0.365 ± 0.130 | 0.399 ± 0.073 |
| BQ_to_PIFA | `original` | 0.299 ± 0.117 | 0.370 ± 0.056 |
| BQ_to_PIFA | `enhanced_median` | 0.622 ± 0.015 | 0.632 ± 0.020 |
| BQ_to_PIFA | `fusion_median` | 0.593 ± 0.011 | 0.639 ± 0.008 |
| BQ_to_PIFA | `original_aug` | 0.244 ± 0.047 | 0.355 ± 0.031 |
| BQ_to_PIFA | `enhanced_rolling` | 0.468 ± 0.044 | 0.488 ± 0.053 |
| BQ_to_PIFA | `fusion_rolling` | 0.496 ± 0.064 | 0.529 ± 0.028 |
| BQ_to_PIFA | `original_wide` | 0.408 ± 0.141 | 0.439 ± 0.100 |
| PIFA_to_BQ | `original` | 0.248 ± 0.029 | 0.337 ± 0.005 |
| PIFA_to_BQ | `enhanced_median` | 0.587 ± 0.058 | 0.614 ± 0.038 |
| PIFA_to_BQ | `fusion_median` | 0.645 ± 0.019 | 0.654 ± 0.015 |
| PIFA_to_BQ | `original_aug` | 0.332 ± 0.178 | 0.392 ± 0.105 |
| PIFA_to_BQ | `enhanced_rolling` | 0.495 ± 0.009 | 0.482 ± 0.009 |
| PIFA_to_BQ | `fusion_rolling` | 0.348 ± 0.147 | 0.398 ± 0.089 |
| PIFA_to_BQ | `original_wide` | 0.220 ± 0.030 | 0.334 ± 0.007 |
<!-- END PHASE6_RESULT_TABLE -->

On these four fixed transfers, median-only improves mean macro-F1 over the original in each direction. The unweighted average of four direction means is 0.300 for original, 0.544 for median-only, and 0.580 for median fusion; this is a descriptive arithmetic summary, not a confidence estimate. Fusion adds to median-only in three directions but loses on BQ→PIFA (0.593 versus 0.622 macro-F1), even though its accuracy there is slightly higher (0.639 versus 0.632). A single metric can hide a different class trade-off. The rolling residual underperforms the median residual in each direction. Rolling fusion loses to rolling-only on LOS→NLOS and PIFA→BQ. The fixed shift/noise augmentation is below original on LOS→NLOS and BQ→PIFA, and seed variability on PIFA→BQ is large (macro-F1 SD 0.178). The wider model also falls below original on PIFA→BQ. We cannot infer that augmentation or capacity in general is ineffective from these particular settings.

### 6.2 Class-level failures and asymmetry

The mean per-class target recalls for the main conditions make the trade-offs visible. Class order is 0: no presence, 1: walking, 2: walking plus arm waving.

<!-- BEGIN PHASE6_RECALL_TABLE -->
| Transfer | Variant | Recall 0 | Recall 1 | Recall 2 |
| --- | --- | ---: | ---: | ---: |
| LOS_to_NLOS | `original` | 0.132 | 0.266 | 0.694 |
| LOS_to_NLOS | `enhanced_median` | 0.998 | 0.142 | 0.368 |
| LOS_to_NLOS | `fusion_median` | 0.777 | 0.208 | 0.652 |
| NLOS_to_LOS | `original` | 0.198 | 0.434 | 0.563 |
| NLOS_to_LOS | `enhanced_median` | 0.593 | 0.710 | 0.316 |
| NLOS_to_LOS | `fusion_median` | 0.795 | 0.784 | 0.206 |
| BQ_to_PIFA | `original` | 0.125 | 0.453 | 0.521 |
| BQ_to_PIFA | `enhanced_median` | 0.935 | 0.520 | 0.454 |
| BQ_to_PIFA | `fusion_median` | 0.978 | 0.122 | 0.843 |
| PIFA_to_BQ | `original` | 0.000 | 0.722 | 0.282 |
| PIFA_to_BQ | `enhanced_median` | 0.954 | 0.410 | 0.490 |
| PIFA_to_BQ | `fusion_median` | 0.895 | 0.402 | 0.670 |
<!-- END PHASE6_RECALL_TABLE -->

The original model predicts no correct class-0 windows on PIFA→BQ across three seeds. Median-only almost perfectly detects class 0 on LOS→NLOS but finds only 14.2% of walking windows. On BQ→PIFA, median fusion assigns 802 of the 933 walking examples accumulated across three runs to class 2. Conversely, on NLOS→LOS, median fusion assigns 743 of 936 class-2 examples to class 1. These are observed confusion counts, not an explanation of why the model errs. They limit any claim that the representation robustly distinguishes the two motions. Source-only validation scores and target outcomes diverge; the sole `b1` source recording is a possible contributor to unreliable model selection, but this study cannot isolate its effect.

### 6.3 Cost and comparison to published protocols

The one-channel CNN has 22,771 parameters; fusion has 22,971 (+200, approximately 0.9%); the wider original has 89,827 (approximately 3.9×). All conditions use 12 epochs and batch size 32; actual wall time varies with input, source size and machine load. The entire Phase 5 run completed in 799.44 s on the local CPU. Measured batched **model-only** target inference means across all transfer/variant cells range approximately 0.047–0.361 ms/window, excluding CSV reading and image transforms; these noisy sub-millisecond timings are not a deployment latency claim. Input tensors require approximately 83.2 KB per one-channel window and 166.4 KB for two-channel fusion in float32. The exact per-cell training and model-only inference timings are in `summary.csv` [6].

Published Wallhack1.8k work uses 1,806 reported spectrograms, a distinct image generation/preprocessing chain, EfficientNetV2 and different split/training definitions [1, 2, 4]. This draft does **not** compare their reported accuracy numerically to ours as if the protocols matched. The earlier Phase 4 original seed-42 LOS→NLOS target result (macro-F1 0.316, accuracy 0.350) is reproduced within rounding by the Phase 5 original seed-42 run [6].

## 7. Limitations

1. The supplied PNG files have no reliable mapping to raw CSV recordings and packet boundaries. Our generated arrays are not verified reconstructions of those images, and the local 1,822/1,818 image counts differ from the publisher's 1,806. The archive version/checksum was not authenticated.
2. Each domain has one no-presence recording. The source train/validation split for that class uses the same `b1` file, separated by one full-window embargo; autocorrelation beyond it and recording-specific cues may remain. Domain-disjoint target windows do not establish participant, day or event independence.
3. Four transfer directions are tested on a single dataset with three seeds and fixed recording membership. The reported sample SD measures run variability, not an uncertainty interval over environments or people. Statistical significance and generalization to other buildings, devices or activity classes remain untested.
4. Median subtraction, rolling subtraction, augmentation and architecture are only the stated variants. Fusion's 200 extra parameters and extra preprocessing, and the lack of equal-capacity two-channel controls, limit causal attribution. No real-time system or end-to-end latency is evaluated.
5. Target labels have been used for the planned final descriptive comparison. Selecting new hyperparameters, variants or claims after seeing these target scores would require an independent evaluation dataset or new data collection.

## 8. Conclusion

Under a fixed recording-aware raw-window protocol, median temporal background subtraction raises mean target macro-F1 over the original amplitude input in all four tested transfers. Two-channel median fusion improves it further in three transfers and reduces it in one. Several conditions fail on particular classes, especially distinguishing walking from walking plus arm waving. These findings support a limited, reproducible study of representation trade-offs; provenance uncertainty, the single `b1` recording and finite target domains prevent a universal robustness or publication-ready novelty claim. Confirmatory testing would need independent recordings or environments, clearer image-to-packet provenance, and a strictly untouched target set.

## References

1. J. Strohmayer and M. Kampel, “Directional Antenna Systems for Long-Range Through-Wall Human Activity Recognition,” *IEEE International Conference on Image Processing*, 2024, pp. 3594–3599. [doi:10.1109/ICIP51287.2024.10647666](https://doi.org/10.1109/ICIP51287.2024.10647666). [Author manuscript](https://arxiv.org/abs/2401.01388).
2. J. Strohmayer and M. Kampel, “Data Augmentation Techniques for Cross-Domain WiFi CSI-Based Human Activity Recognition,” *Artificial Intelligence Applications and Innovations*, 2024, pp. 42–56. [doi:10.1007/978-3-031-63211-2_4](https://doi.org/10.1007/978-3-031-63211-2_4). [Author manuscript](https://arxiv.org/abs/2401.00964).
3. Y. Zheng, Y. Zhang, K. Qian, G. Zhang, Y. Liu, C. Wu and Z. Yang, “Zero-Effort Cross-Domain Gesture Recognition with Wi-Fi,” *ACM MobiSys*, 2019, pp. 313–325. [doi:10.1145/3307334.3326081](https://doi.org/10.1145/3307334.3326081). [Author PDF](https://tns.thss.tsinghua.edu.cn/~yangzheng/papers/Zheng-Widar3-MobiSys2019.pdf).
4. J. Strohmayer and M. Kampel, *Wallhack1.8k Dataset*, Zenodo v1.0.2, 2025. [doi:10.5281/zenodo.15147388](https://doi.org/10.5281/zenodo.15147388).
5. This repository, [Phase 1 split/provenance](phase1_provenance_and_splits.md), [Phase 2 audit](phase2_dataset_audit.md), [Phase 3 preprocessing](phase3_preprocessing.md), and `configs/wallhack_raw_splits_v1.json` (local primary data audit artifacts).
6. This repository, [Phase 5 experiment protocol](phase5_experiment_protocol.md), [Phase 5 results](phase5_results.md), `configs/phase5_comparison_v1.json`, and ignored `outputs/phase5_comparison_v1/` (local experiment artifacts).
