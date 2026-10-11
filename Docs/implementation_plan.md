# Implementation Plan — Traffic Sign Recognition

Classical image processing + classical ML only. CPU only, Python 3.13, no network at inference. Ranked on **weighted F1** against other teams.

## Key dates

| Milestone                                | Date             | What it means for us                                                                                               |
| ---------------------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------ |
| Phase 0 dry run (10% of hidden test set) | 26 Nov, 11:59 PM | Must have a _working end-to-end submission_ by here. Ungraded, but it's the only chance to catch environment bugs. |
| Final submission (Phase 1)               | 10 Dec, 11:59 PM | Latest commit is graded. Don't push after this.                                                                    |
| Two-hour extension (Phase 2)             | 12 Dec, 2–4 PM   | Unknown new requirement; we extend our own pipeline.                                                               |
| Discussion                               | 13 Dec           | Every member may be questioned individually.                                                                       |

Today is 5 Oct 2026, so there are about 7 weeks to Phase 0 and 9 weeks to the final deadline.

## Guiding principles

1. **Submission safety before accuracy.** A crash or bad CSV = score of zero. Get a dumb-but-valid pipeline committed first, then improve it.
2. **Every design choice must be defensible.** Keep an experiment log from day one (what we tried, the numbers, why we kept or dropped it). It becomes the report and the discussion prep.
3. **Keep the pipeline modular and simple enough that anyone on the team can modify it in two hours.** The extension tests this directly.
4. **Measure with weighted F1 and a confusion matrix**, not only accuracy, since that's the competition metric.

## Phase A — Setup and data understanding (Week 1)

- [x] Create the private GitHub repo; agree on branches and who merges.
- [x] Download the dataset and the code template; read the template line by line.
- [x] Create a Python 3.13 virtual environment that mirrors the autograder from the start.
- [x] Exploratory analysis: image sizes, class counts (imbalance?), file naming, color mode, alpha channel, background style.
- [ ] Build a contact sheet per class and **catalogue the defects** (uneven lighting, glare, occlusion, blur). Count roughly how common each is.
- [ ] Create a fixed **stratified train/validation split** with a fixed seed and save the split file. Never tune on the final holdout.
- [ ] Write `evaluate.py`: weighted F1, per-class precision/recall, confusion matrix.

**Done when:** we know what the data looks like, and have a reproducible evaluation script.

## Phase B — Safe baseline submission (Week 2)

Goal: a complete, boring, _valid_ submission well before Phase 0.

- [ ] Repo layout at root: `requirements.txt`, `predict.py`, model file(s), plus our own `src/` and `train.py`.
- [ ] `predict.py` accepting **exactly** `--input-dir` and `--output-csv`.
- [ ] Only process files ending in `.png`; ignore everything else.
- [ ] Output header exactly `file_name,class`, one row per `.png`, full filename, integer label 0–4.
- [ ] Wrap each image in `try/except`; on failure write a fallback label (most frequent class) so the row still exists and the script never crashes.
- [ ] Simple baseline: resize, HSV color histogram + a basic classifier. Commit trained model.
- [ ] Test in a **clean venv from `requirements.txt` only**, as a non-root user, with the network disabled.

**Done when:** a fresh clone + `pip install -r requirements.txt` + the exact autograder command produces a valid CSV.

## Phase C — Preprocessing (Weeks 2–3)

Handle the defects deliberately, one at a time, and measure each addition on the validation set.

| Defect                    | Candidate fix                                                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Uneven lighting           | CLAHE on the lightness/value channel; illumination normalization                                              |
| Glare / saturation        | Work in HSV/Lab; clip highlights; use hue + chroma rather than raw RGB                                        |
| Blur                      | Light denoising; avoid features that depend on fine edges; optionally unsharp mask                            |
| Noise                     | Gaussian / median / bilateral filtering                                                                       |
| Partial occlusion         | Robust features (histograms, region-wise features); optionally augment training data with synthetic occlusion |
| Different sizes / margins | Normalize: crop to sign region, resize to a fixed size                                                        |

- [ ] Implement preprocessing as small pure functions in `src/preprocess.py`.
- [ ] Ablation table: baseline vs each added step (F1 on validation).

## Phase D — Segmentation and localization (Weeks 3–4)

- [ ] Color segmentation in HSV (red: two hue ranges because red wraps around; blue range) with thresholds tuned on data, not guessed.
- [ ] Morphology (opening/closing) to remove specks and fill gaps.
- [ ] Largest-connected-component / contour selection to find the sign; crop a tight bounding box.
- [ ] Shape analysis: contour approximation (vertices), circularity, solidity, aspect ratio.
- [ ] Fallback path when segmentation fails (use the whole image) so nothing crashes.
- [ ] Visualize segmentation masks on failure cases.

## Phase E — Feature extraction (Weeks 4–5)

Build features in groups so each group can be ablated:

1. **Color features:** HSV histograms and the red/blue/white/black pixel ratios inside the sign.
2. **Shape features:** circularity, polygon vertex count (triangle vs circle), solidity, extent, Hu moments.
3. **Inner-content features:** crop the sign interior and compute **HOG** (and optionally LBP) on a fixed-size grayscale crop. This is what separates "20" from "30" and the truck sign from the others.
4. **Layout features:** pixel/ink density on a coarse grid over the interior.

- [ ] Feature scaling (fit only on training data, saved with the model).
- [ ] Ablation: which feature groups contribute, per class.

## Phase F — Classifier and tuning (Weeks 5–6)

- [ ] Candidates: SVM (RBF), k-NN, Random Forest, gradient boosting, logistic regression.
- [ ] Stratified k-fold cross-validation; `class_weight="balanced"` if classes are imbalanced.
- [ ] Hyperparameter search (grid/random) scored on **weighted F1**.
- [ ] Set `random_state` everywhere for determinism.
- [ ] Error analysis: open every misclassified validation image, label the cause (defect / segmentation / feature / classifier) and fix the most common cause first.
- [ ] Optional: data augmentation (rotation, brightness/contrast, blur, noise, synthetic occlusion) to simulate the hidden-test defects.
- [ ] Final model: retrain on all labeled data with the chosen config; save with `joblib` and commit (compress if large).

## Phase G — Phase 0 dry run (by 26 Nov)

- [ ] Submit repo link, read-only token, team member names and IDs.
- [ ] Read the score and errors; fix environment or format problems immediately.
- [ ] Compare the Phase 0 score to our local validation score. A large gap means overfitting or a distribution mismatch.

## Phase H — Final hardening (26 Nov – 10 Dec)

- [ ] Improvements driven by error analysis only. No last-minute risky rewrites.
- [ ] Run the full autograder simulation again from a clean clone.
- [ ] Run `predict.py` twice and diff the two CSVs (must be identical).
- [ ] Test with extra files in the input folder (`.DS_Store`, `.jpg`, `Thumbs.db`) and an empty folder.
- [ ] Confirm the **latest commit** is the intended one and is pushed _before_ 10 Dec, 11:59 PM. Aim for a day early.
- [ ] Rotate or revoke the token after grading if appropriate.

## Phase I — Report and discussion prep (in parallel from Week 5)

**Report must contain:** why each color space, why each feature, why this classifier, how each defect was handled, and quantitative results (accuracy, weighted F1, confusion matrix, per-class metrics) plus the ablation tables and failure analysis.

- [ ] Write the report incrementally from the experiment log, not at the end.
- [ ] Every member can explain every stage of the pipeline.
- [ ] Mock Q&A: one member asks "why X and not Y?" about each choice.

## Phase J — Preparing for the two-hour extension (12 Dec)

The extension adds an unknown requirement, e.g. new classes, a new defect type, an extra output, or a speed/size constraint. Preparing now:

- [ ] Keep stages decoupled (`preprocess` → `segment` → `features` → `classify`) with clear function signatures.
- [ ] Config values (thresholds, sizes, hyperparameters) in one place, not scattered.
- [ ] `train.py` runs end to end in a few minutes with one command, so we can retrain quickly if classes or data change.
- [ ] A short `README` explaining each module and how to retrain.
- [ ] Rehearse: "add a 6th class" and "handle a new defect" as practice drills with a 2-hour timer.

## Suggested team split (up to 4 people)

| Role                         | Owns                                                                                   |
| ---------------------------- | -------------------------------------------------------------------------------------- |
| Data & evaluation            | Dataset analysis, splits, `evaluate.py`, error analysis                                |
| Preprocessing & segmentation | Defect handling, color masks, morphology, cropping                                     |
| Features & classifier        | Feature groups, model selection, tuning                                                |
| Integration & submission     | `predict.py`, requirements, clean-env tests, Phase 0/final submission, report assembly |

Everyone must still understand _all_ stages. Rotate code reviews so each person reads another's module.

## Risk register

| Risk                                                       | Mitigation                                                                                                                |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `pip install` fails on Python 3.13                         | Test in a clean 3.13 venv; use versions with 3.13 wheels; prefer `opencv-python-headless`; avoid heavy or exotic packages |
| Model file incompatible with the installed library version | Train with the same pinned scikit-learn version listed in `requirements.txt`                                              |
| Model too large for GitHub                                 | Commit compressed (`.zip`/`.gz`), decompress at run time inside the code                                                  |
| Crash on one odd image                                     | Per-image `try/except` + fallback label; still write the row                                                              |
| Non-determinism                                            | Fixed seeds, no multithreaded randomness; diff two runs                                                                   |
| Hard-coded paths                                           | Use only the two CLI args and relative paths from the script location                                                     |
| Overfitting to validation set                              | Keep a final untouched holdout; limit the number of tuning rounds                                                         |
| Wrong color order (OpenCV BGR vs RGB)                      | One loader function; test on sample images                                                                                |
| Pushing after the deadline                                 | Freeze a day early; check commit timestamps                                                                               |

## Pre-submission checklist

- [ ] `requirements.txt` installs in a clean Python 3.13 environment
- [ ] `python predict.py --input-dir <dir> --output-csv predictions.csv` works as non-root, offline
- [ ] Header is exactly `file_name,class`; one row per `.png`; integer labels 0–4
- [ ] Non-`.png` files ignored; empty folder handled
- [ ] Two runs give identical output
- [ ] Model files committed and loaded by relative path
- [ ] Runs on CPU in reasonable time
- [ ] Repo is private; the token is read-only, single-repo, Contents access
- [ ] Submission includes link, token, and all member names and IDs (one submission per team)
- [ ] Report complete; all members ready for the discussion
