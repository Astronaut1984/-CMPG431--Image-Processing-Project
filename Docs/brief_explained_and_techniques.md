# Project Brief Explained — Section by Section, with Recommended Techniques

Source: *Computer Engineering — Image Processing Course, Traffic Sign Recognition: Project Brief* (6 pages).

---

## 1. Overview

**What it says:** Build a complete image classification pipeline for traffic signs using *classical* image processing and *classical* machine learning. You design the whole chain: cleanup → segmentation/feature extraction → classification. AI coding assistants are allowed, but you must be able to explain, adapt and defend what you submit. Results are ranked against other teams.

**What it means:** There is no deep learning or pretrained network. Accuracy comes from your understanding of the images: what separates the classes, and how to make that signal robust to defects. AI help is fine, but the oral defense and the two-hour extension are designed to expose pipelines nobody understands.

**Techniques:**
- Treat the pipeline as four swappable stages: `preprocess → segment → extract features → classify`.
- Keep an experiment log so every choice has evidence behind it.

---

## 2. Learning Objectives

| Objective | What to do |
|---|---|
| Apply classical image processing to imperfect data | Color-space transforms, filtering, morphology, contour/shape analysis |
| Design and justify a feature strategy | Choose features per class difference, run ablations, explain each |
| Train and evaluate a classical classifier | SVM / k-NN / Random Forest / boosting with cross-validation |
| Diagnose failures and adapt under time pressure | Error analysis habit; modular code; one-command retraining |
| Communicate and defend decisions | Write the report as you go; mock Q&A |

---

## 3. The Dataset

**What it says:** All teams share one dataset with five classes. Images contain realistic defects (uneven lighting, glare, partial occlusion, blur). "Do not assume clean input."

| Label | Class | Visual signature (from the sample images) |
|---|---|---|
| 0 | Speed Limit 20 | White disc, red ring, black digits "20" |
| 1 | Speed Limit 30 | White disc, red ring, black digits "30" |
| 2 | No Heavy Trucks | White disc, red ring, red truck + black car |
| 3 | Priority at Intersection | White triangle, red border, black cross-road symbol |
| 4 | Go Straight | Blue disc, white border, white arrow |

**What it means for the classifier, class by class:**

- **Class 4 (blue disc)** is the easiest: it is the only one dominated by blue. A color feature alone nearly solves it.
- **Class 3 (triangle)** is separated by *shape* (3 polygon vertices vs a circle) plus red-and-white color.
- **Classes 0, 1, 2** are all red-ringed white circles, so color and outer shape are **identical**. They differ only in the *interior content*:
  - **0 vs 1** differ in a single digit ("2" vs "3"). This is the hardest pair and likely where most errors will happen.
  - **2** has large red area *inside* the circle (the truck), unlike 0/1 which have only black ink.

**Techniques:**
- Color (HSV) + shape features resolve {3, 4} and group {0, 1, 2} vs the rest.
- **Interior-content features (HOG, grid ink density, Hu moments of the digit region)** separate 0 / 1 / 2.
- Possible two-level approach: a first classifier or rule for sign type, then a specialist for the red-circle group. Only do this if it beats a single classifier in validation.

**Handling defects (the brief says do this "deliberately"):**

| Defect | Techniques |
|---|---|
| Uneven lighting | CLAHE on L (Lab) or V (HSV); work with hue/chroma rather than raw RGB; local normalization |
| Glare | Use HSV/Lab; saturation-aware masks; clip or inpaint very bright regions |
| Blur | Prefer shape- and region-based features over fine edges; HOG with coarser cells; optional sharpening; augment with blurred copies |
| Partial occlusion | Histogram/regional features that degrade gracefully; train with synthetic occlusion |
| Noise | Gaussian, median or bilateral filter |

Also check class balance. If it is imbalanced, the weighted F1 metric and `class_weight="balanced"` matter.

---

## 4. What You Must Deliver

1. **Working pipeline in a private GitHub repo** covering preprocessing, segmentation/feature extraction and classification, run by an autograder.
2. **Technical report** justifying every decision (color spaces, features, classifier, defect handling) with quantitative results: accuracy, confusion matrix, per-class performance. Used in the discussion.
3. **Discussion**, where you defend specific choices.

**Techniques / practice:**
- For the report, produce these from your evaluation script: weighted F1, per-class precision/recall/F1, a confusion matrix plot, and ablation tables (each preprocessing step, each feature group, each classifier).
- Save failure-case images with their predicted and true labels. They make the report and discussion concrete.

---

## 5. Submission Contract (automatic grading, read carefully)

### 5.1 How to submit
- Private repo; **fine-grained read-only token** with Contents access to *that one repo only*.
- Submit: repo link, token, names and IDs of all members. **One submission per team.**

### 5.2 Repository layout (at the root)
- `requirements.txt`: every third-party package.
- `predict.py`: the entry point.
- Trained model files **committed in the repo** (the autograder trains nothing). Large ones may be committed as `.zip`/`.gz` and decompressed in code at run time.
- A code template is provided. Start from it.

**Techniques:**
- Save models with `joblib` (or `pickle`), together with scaler/encoder objects, so inference reproduces training-time preprocessing exactly.
- Pin the scikit-learn version in `requirements.txt` to the one used for training (saved models can break across versions).
- Load files via paths relative to `predict.py` (`Path(__file__).parent`).

### 5.3 How it is run
Clone → fresh Python 3.13 environment → `pip install -r requirements.txt` → `python predict.py --input-dir <path> --output-csv predictions.csv`. `predict.py` must accept **exactly** those two arguments.

**Technique:** use `argparse` with just `--input-dir` and `--output-csv`.

### 5.4 Runtime environment
Python 3.13, **CPU only**, non-root, **no network** at run time, and **deterministic** (two runs → same predictions).

**Techniques:**
- Choose libraries with Python 3.13 wheels (numpy, scipy, scikit-learn, scikit-image, opencv-python-headless are typical choices; verify installs in a clean 3.13 venv).
- Set `random_state` on every stochastic component; avoid algorithms whose result depends on thread timing.
- No downloads at run time (no model fetching, no `nltk.download`-style calls).
- Keep inference fast and light. Classical features + SVM/RF are cheap on CPU.

### 5.5 Input rules
Only process files whose names end in `.png`; ignore everything else (OS junk files).

**Technique:** `[p for p in sorted(dir.iterdir()) if p.name.endswith(".png")]`. Consider whether to treat the check as case-sensitive; the brief says "end in `.png`". Sorting gives stable output order.

### 5.6 Output rules
Header `file_name,class`; one row per `.png`; full filename including `.png`; integer label from the Section 3 table.

**Techniques:**
- Write the CSV with Python's `csv` module; cast labels with `int()` so there are no `2.0` or numpy-type artifacts.
- Validate the CSV in a test: row count equals the `.png` count, labels are in {0..4}.

### 5.7 What causes a score of zero
Clone fails or `requirements.txt` doesn't install; `predict.py` crashes or writes no CSV; the CSV is missing or invalid. A missing image row or an invalid label only counts as wrong for that image.

**Technique: defensive design.**
- Wrap the per-image processing in `try/except`; on failure still emit a valid fallback label for that file.
- Wrap model loading carefully, since it is a single point of failure, and test it from a clean clone.

### 5.8 Allowed techniques
Classical image processing and classical ML only. **Deep learning and pretrained neural networks are forbidden** (risk: disqualification). If unsure, ask the TA *before* relying on it.

**Allowed (typical):** color-space conversion, filtering, thresholding, morphology, contours, Hough transform, HOG, LBP, SIFT/ORB-style descriptors, moments, histograms; SVM, k-NN, Random Forest, gradient boosting, logistic regression, PCA, naive Bayes.
**Not allowed:** CNNs, pretrained embeddings, transfer learning, any neural-network feature extractor.
**Ask the TA about borderline cases**, such as a small MLP classifier, or a bag-of-visual-words pipeline.

---

## 6. Phase 0: Ungraded Dry Run

**What it says:** Your repo is run exactly as in Section 5 on **10% of the hidden test set**. You get a score and any errors. It is not graded and not for ranking.

**What it means:** It is a free test of the whole contract on real hidden data. It also gives a first read on whether your validation score generalizes.

**Techniques:**
- Have a valid submission ready *before* 26 Nov so there is time to react to errors.
- Compare the Phase 0 score with your local validation score; a big drop signals overfitting or a train/test distribution gap (e.g. defects you didn't simulate). Use that to guide the next rounds of augmentation or preprocessing.

---

## 7. Grading Breakdown

| Component | Weight | How graded |
|---|---|---|
| Main project | 60% | **Weighted F1** on the hidden test set, **ranked** against all teams |
| Two-hour extension | 20% | Described in a separate document at that time |
| Discussion & presentation | 20% | Oral defense of main project and extension |

**Weighted F1 explained:** F1 per class (harmonic mean of precision and recall), averaged with weights proportional to each class's number of test samples. It rewards good performance on frequent classes but still penalizes bad performance on any class.

**Ranking matters:** your points depend on your *position*, not the raw score. Small gains can move you up, so late tuning is worth doing, but safely.

**Techniques:**
- Optimize the metric you're graded on: use `f1_score(average="weighted")` for model selection.
- Use stratified cross-validation for stable estimates.
- Analyze the confusion matrix; the 0-vs-1 confusion probably decides the ranking.

**Deadlines:** the autograder uses the **latest commit**; anything pushed after the deadline is late and penalized, checked by commit timestamp.

**Technique:** tag a release candidate, freeze a day early, and verify the last commit's timestamp.

---

## 8. The Discussion

In-person, all members present, **individual questions possible**, covering both the main project and the extension.

**Preparation techniques:**
- Each member should be able to explain every stage, with the numbers that justify it (ablation results, why each threshold or parameter value).
- Prepare answers to: "Why this color space?", "Why HOG and not X?", "Why this classifier?", "What fails and why?", "What would you change with more time?"
- Rotate code ownership during development so nobody knows only one part.

---

## 9. The Two-Hour Extension

**What it says:** After submission you get a document describing a new requirement and have **exactly two hours** (12 Dec, 2–4 PM) to extend your own pipeline using only your existing understanding. Details are not released in advance. It tests whether you understand your own project, not whether you can build something new.

**What it means:** Plausible extensions: a new sign class, a new defect type, a new output (e.g. confidence, bounding box), different input format, or a speed or model-size constraint. You can't know which.

**Techniques to be ready for anything:**
- **Modular code:** isolated stages with clear inputs and outputs, so you can change one without breaking others.
- **Central config** for thresholds, image size, feature settings, hyperparameters.
- **One-command retraining** (`python train.py`) that finishes in minutes, so adding data or classes is cheap.
- **Understood features:** know which features separate which classes, so you can quickly add a feature for a new class.
- **Drill:** rehearse with a timer, e.g. "add a sixth class," "make it robust to heavy rotation," "output a confidence score."

---

## 10. Constraints

- Maximum team size **4**.
- Classical IP and classical ML only.
- AI coding assistants permitted, but you are fully responsible for understanding and being able to modify everything.
- Same dataset and same evaluation for all teams.

**Technique:** use AI to speed up boilerplate and to explain concepts, but test and read every suggestion; ask "why does this work?" each time. Keep notes on why each component exists.

---

## 11. Timeline

| Milestone | Date |
|---|---|
| Phase 0 dry run | 26 Nov, 11:59 PM |
| Final submission (Phase 1) | 10 Dec, 11:59 PM |
| Two-hour extension (Phase 2) | 12 Dec, 2–4 PM |
| Discussion Day | 13 Dec |

Note the tight gap: only two days between the final submission and the extension, and one day more to the discussion. The pipeline and the report should be finished and understood *before* 10 Dec.

---

## 12. A Note on Using AI

Reinforces Sections 1, 9 and 10: use AI freely, but the extension and the discussion separate teams who understood their work from those who outsourced it.

**Practical habit:** whenever something works (or fails), write one line in the log: *what changed, what the metric did, why we think so.*

---

## Technique Cheat Sheet (pipeline view)

| Stage | Purpose | Candidate techniques |
|---|---|---|
| Load / normalize | Consistent input | One loader (RGB order), resize to fixed size, handle alpha channel |
| Illumination correction | Uneven lighting, glare | CLAHE on L/V channel, gamma correction, local normalization |
| Denoise / deblur | Noise, blur | Gaussian, median, bilateral; unsharp mask |
| Color space | Robust color cues | HSV (hue for red/blue), Lab (lightness/chroma) |
| Segmentation | Isolate the sign | HSV thresholds (two red hue ranges, blue), morphology, connected components, contours |
| Shape features | Circle vs triangle | `approxPolyDP` vertex count, circularity, solidity, extent, Hu moments |
| Color features | Blue vs red, truck | HSV histograms, red/blue/white/black pixel ratios, ratios inside the interior |
| Interior features | 20 vs 30 vs truck | HOG, grid ink density, LBP, moments on the interior crop |
| Scaling / reduction | Stable training | StandardScaler, optional PCA |
| Classifier | Decision | SVM (RBF), k-NN, Random Forest, gradient boosting |
| Model selection | Avoid overfitting | Stratified k-fold CV, grid/random search on weighted F1 |
| Augmentation | Robustness to defects | Brightness/contrast, blur, noise, rotation, synthetic occlusion |
| Evaluation | Report evidence | Weighted F1, per-class metrics, confusion matrix, ablations |
| Packaging | Pass the autograder | `argparse`, `.png` filter, `try/except` per image, `joblib`, pinned requirements, relative paths |
