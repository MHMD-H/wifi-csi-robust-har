# Wi-Fi CSI HAR - Seven-Phase Task Plan

## Goal and working rules

Build a reproducible Wallhack1.8k human activity recognition project and evaluate whether the proposed dual-view CSI representation improves cross-domain generalization. The three classes are No Presence (0), Walking (1), and Walking + Arm Waving (2). The four acquisition domains are LOS/BQ, LOS/PIFA, NLOS/BQ, and NLOS/PIFA.

- Execute the phases in order. The checkboxes record work completed and verified; do not mark a phase complete because code exists without a successful run and documented evidence.
- Complete all tasks within the current phase without stopping after every task. At the end of **each phase**, report what changed, verification and results, unresolved limitations, and the next phase. **Stop and wait for a new explicit prompt from the user before starting the next phase.** A prompt to start a phase authorizes its tasks, but does not authorize the following phase.
- Do not modify the original files under `data/raw/`. Keep raw data, generated data, checkpoints, and large outputs out of Git. Never report a scientific improvement before measuring it.
- Keep target-domain labels out of training, preprocessing fitting, hyperparameter tuning, checkpoint selection, and source validation. Use them only for final evaluation under the documented protocol.
- Record dataset version, source/target domains, recording IDs, window boundaries, split membership, preprocessing configuration, random seeds, model configuration, and result paths for every experiment.

## Current starting point

Phases 1-6 are recorded as complete in this plan. The repository contains a raw-CSV loader, a supplied-PNG loader, a run dataset exploration notebook, a raw-window split manifest, preprocessing modules, trained checkpoints, experimental results, and manuscript drafts. The Wallhack1.8k audit reports 44 raw recordings (737,281 packet rows), 1,822 PNGs, 1,818 labeled PNGs, four unlabeled PNGs, and three timestamp reversals. Supplied PNG-to-recording/packet provenance is **not established**, so the research experiments use traceable raw-derived windows. Recheck current artifacts before making any demo claims. Phase 7 is newly planned and has not been implemented.

## Phase 1 — Resolve image provenance and define leakage-safe splits

**Outcome:** A documented, executable evaluation protocol that prevents the same or overlapping packet windows from appearing on both sides of a source train/validation or source/target evaluation boundary.

- [x] Inspect bundled dataset documentation, any available image-generation code, image IDs, labels, raw recording names, and timestamps for a defensible mapping from supplied PNGs to source recordings and packet intervals.
- [x] Record what can and cannot be established about PNG origin, window length, stride, and overlap. Do not infer recording provenance from `image_id` or `room` alone.
- [x] If provenance cannot be recovered, design and implement window generation from raw CSVs with explicit `domain`, `recording_id`, `start_packet`, `end_packet`, and `class` metadata. Retain the supplied PNGs for inspection and clearly distinguish them from regenerated experimental images.
- [x] Define source train/validation and held-out target-domain protocols for LOS→NLOS, NLOS→LOS, BQ→PIFA, and PIFA→BQ. Partition recordings before generating windows when feasible; where only one recording exists for a class in a source domain, document the constraint and use a justified, nonoverlapping temporal holdout with a sufficient gap, without calling it recording-independent validation.
- [x] Add checks that flag shared recording intervals, duplicated samples, and any target-domain use outside final evaluation. Save split manifests under `configs/` or `docs/` without raw payloads.

**Completion evidence:** Protocol document, reproducible split manifest/generator, and passing leakage checks on the selected evaluation setup. Any remaining limitation is explicit.

**Gate:** Report Phase 1 results and stop. Wait for the user's prompt to begin Phase 2.

## Phase 2 — Complete the dataset audit (REQ-01)

**Outcome:** Verified dataset loading and a reviewable account of data integrity and limitations.

- [x] Update `notebooks/01_dataset_exploration.ipynb` with the Phase 1 provenance/split conclusions and rerun relevant cells.
- [x] Investigate the three timestamp reversals and identify their recordings and practical impact. Audit every raw CSI row for missing or malformed values if feasible; otherwise make the sampled scope and residual risk explicit.
- [x] Verify class labels, domain membership, image dimensions, unlabeled PNGs, file counts, and class distribution; document any discrepancies between local counts and published counts without assuming either count is wrong.
- [x] Implement reusable data validation in `src/wifi_csi_har/data/validation.py` and confirm the loader works for every selected recording and labeled image.
- [x] Document dataset structure, label meanings, available metadata, split policy, and unresolved limitations in `docs/` and update the README accurately. Keep one canonical notebook in `notebooks/`.

**Completion evidence:** Rerunnable notebook, concise audit report, loader/validation results, and a defensible REQ-01 checklist. Do not mark REQ-01 fully complete while a requirement remains unsupported.

**Gate:** Report Phase 2 results and stop. Wait for the user's prompt to begin Phase 3.

## Phase 3 — Build CSI image preprocessing and enhancement (REQ-02, REQ-04)

**Outcome:** Reproducible original and motion-enhanced views, each linked to its raw window and label.

- [x] Confirm packet/time and subcarrier axes and construct `52 × 400` amplitude arrays from validated raw CSI windows. Preserve the unenhanced view for fair comparison.
- [x] Define and implement missing/corrupted-value handling and consistent normalization. Fit any learned statistics on source training data only and reuse them unchanged for source validation and target tests.
- [x] Implement and compare reasonable temporal background suppression and motion-sensitive enhancement methods; retain configuration choices and investigate loss of activity information.
- [x] Save optional generated images/caches only under ignored data/output directories. Add representative before/after plots for every class and acquisition domain.
- [x] Verify output shapes, finite values, determinism, label/recording traceability, and absence of target-test-statistics leakage.

**Completion evidence:** Working preprocessing modules, saved configuration, visual comparisons, and verification runs on all four domains.

**Gate:** Report Phase 3 results and stop. Wait for the user's prompt to begin Phase 4.

## Phase 4 — Train and evaluate an original-view baseline (REQ-03)

**Outcome:** A reproducible three-class CNN baseline with at least one truly held-out domain evaluation.

- [x] Implement a lightweight CNN or ResNet18 original-view baseline, source training loop, source-only validation, metrics, and checkpoint selection.
- [x] Use the Phase 1 split protocol, fixed seeds, and the Phase 3 preprocessing; log training and inference costs along with configurations and split IDs.
- [x] Run at least one source-to-unseen-domain experiment; report accuracy, macro-F1, balanced accuracy, per-class recall, confusion matrix, and inference time.
- [x] Save source-validation-selected checkpoints, metrics, and confusion matrix under `outputs/`. Document limitations and compare with published numbers only when the evaluation protocols actually match.

**Completion evidence:** A repeatable train/evaluate command, saved checkpoint/config/results, and at least one evaluated unseen-domain transfer.

**Gate:** Report Phase 4 results and stop. Wait for the user's prompt to begin Phase 5.

## Phase 5 — Evaluate enhancement, dual-view fusion, and ablations (REQ-05, REQ-06)

**Outcome:** Fair experimental evidence about whether enhancement and fusion help cross-domain transfer.

- [x] Train original-only, enhanced-only, and original+enhanced channel-fusion models using matching splits, budgets, validation rules, and evaluation metrics.
- [x] Evaluate LOS→NLOS, NLOS→LOS, BQ→PIFA, and PIFA→BQ under the documented source/target definition. Never choose a checkpoint based on target results.
- [x] Add conventional augmentation comparison, enhancement/fusion ablations, multiple random seeds, and model capacity/inference-cost comparisons.
- [x] Analyze per-class errors and failures; report variability and negative results as clearly as improvements.
- [x] Save configs, split IDs, source-validation checkpoints, per-run metrics, aggregated tables, and plots so every reported number can be traced to a run.

**Completion evidence:** Completed reproducible comparison table for all required directions and configurations, with ablations, error analysis, and limitations.

**Gate:** Report Phase 5 results and stop. Wait for the user's prompt to begin Phase 6.

## Phase 6 — Analyze results and draft the research paper (REQ-07)

**Outcome:** University report and manuscript draft grounded in the experiments actually run.

- [x] Review relevant primary research and record citations; identify the exact research question and how the proposed method differs from related methods.
- [x] Write Abstract, Introduction, Related Work, Problem Statement, Proposed Methodology, Experimental Setup, Results and Discussion, Limitations, Conclusion, and References.
- [x] Include dataset/split provenance, leakage safeguards, model and preprocessing settings, seeds, metrics, computational costs, cross-domain tables, ablations, and failure cases.
- [x] Separate measured findings from hypotheses; avoid novelty, superiority, or publication claims unsupported by comparable evidence.
- [x] Check that paper numbers match saved experiment artifacts and that another researcher can reproduce the protocol from the repository documentation.

**Completion evidence:** Reviewable report and paper drafts plus a traceability check from each quantitative claim to saved runs.

**Gate:** Report Phase 6 completion and stop. Wait for the user's prompt to begin Phase 7.

## Phase 7 - Build a paired CSI/video showcase and separate Wallhack model demo

**Outcome:** A presentation-ready local app with two honest, clearly labeled demonstrations: synchronized real video and CSI from WiMANS; actual predictions from this project's trained Wallhack1.8k model on Wallhack raw recordings. Video is observational context, never an input to the current Wallhack model.

**Source data:** [WiMANS official repository](https://github.com/huangshk/WiMANS) and its [Kaggle dataset](https://www.kaggle.com/datasets/shuokanghuang/wimans). A WiMANS sample has matching IDs across `video/<id>.mp4`, `wifi_csi/mat/<id>.mat` or `wifi_csi/amp/<id>.npy`, and `annotation.csv`. Samples are approximately 3 seconds, may contain multiple people, and have different activities and signal dimensions from Wallhack1.8k. Download only a tiny verified subset for presentation; never download the full ~53 GB archive. WiMANS is visualization-only for this phase: do not train or adapt a model on it. Do not imply that a WiMANS clip corresponds to a Wallhack recording or can be scored by the existing checkpoint.

- [ ] Inspect the existing project and dataset licenses. First list the actual downloadable Kaggle files and verify that individual files are accessible; then retrieve only `annotation.csv` and one or a few matched `video/<id>.mp4` plus `wifi_csi/amp/<id>.npy` files (or a matching `.mat` if required). Do not fetch the full dataset or an archive that contains the full dataset. Confirm paired IDs, duration, time alignment, labels, local availability and offline playback before committing to the showcase. Keep downloaded media under ignored `data/` and document how to acquire the selected samples; do not put dataset assets or personal recordings in Git.
- [ ] Build a deterministic Python data adapter that loads WiMANS amplitude and annotations for the paired clip, provides a time axis consistent with that sample, and exposes plot-ready CSI values. Check array shape, sample timing, NaN/invalid values and video duration. If only clip-level pairing rather than frame/packet timestamps is documented, synchronize at clip level and label finer timing as unverified.
- [ ] In a **separate Wallhack model section**, load a fixed saved checkpoint with its own stored normalization and view configuration, replay traceable `400`-packet raw windows, run actual inference, and show image, predicted class and a recording timeline. Any displayed ground truth must be labeled separately; do not substitute true labels or cached metrics for live model output. Select checkpoint/config without tuning on target test performance. Existing final predictions may only be used if plainly labeled as prerecorded inference output.
- [ ] Add a minimal frontend under `frontend/` using Next.js/React, Tailwind CSS and shadcn/ui for layout, Recharts for CSI/time and prediction timelines, Lucide React for icons, and Motion only where a small playback transition is useful. Use a simple local Python adapter/API for the existing inference code as needed. Skip auth, settings, localization, ornamental component libraries, complex state management and other unrelated packages. Keep the video player and CSI chart linked to the same WiMANS sample ID, with clear pause/play and sample selection.
- [ ] Show explicit headings and on-screen disclosures: `WiMANS: synchronized video + CSI (visualization, no Wallhack prediction)` and `Wallhack1.8k: CSI model predictions (no paired video)`. Do not suggest live sensor capture, sensor fusion, or evaluated cross-dataset prediction where none exists. Include at least one authentic error or limitation if showing predictions, not only selected successes.
- [ ] Document local/offline startup, dataset placement, backend/frontend commands, chosen files and expected demo sequence. Verify a cold start, actual MP4 playback, CSI plot alignment at the documented granularity, real checkpoint inference, readable display on a presentation screen and graceful handling of missing WiMANS files. If individual files cannot be accessed without downloading the full ~53 GB archive, document the blocker and preserve a functioning Wallhack-only section without fake paired media or training on WiMANS.

**Completion evidence:** Runnable offline demo with verified paired WiMANS sample, actual Wallhack inference, honest labeling, setup instructions and a short presentation script. If paired assets cannot be obtained or verified, mark the WiMANS part incomplete and state why.

**Gate:** Report Phase 7 results and stop. Any move toward live hardware, WiMANS retraining, or production deployment requires a new user prompt.
