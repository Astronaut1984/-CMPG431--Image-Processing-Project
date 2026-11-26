# Traffic Sign Recognition: Abdallah's Pipeline

*This file was `Docs/README.md` until 2026-11-16. It is the main reference for anyone, person or AI agent, working in `Abdallah/`.*

**Working here**
- Use `py -3.13` (the plain `python` on this laptop has no numpy). Set `PYTHONDONTWRITEBYTECODE=1`.
- The `.py` files are the source of truth: `predict.py` + `pipeline/` run at grading, `train.py` makes `model.joblib`. `pipeline/pipeline.ipynb` and `research/notebooks/` are documented copies of them. After changing a `.py` file, re-run the pipeline notebook: its section 15 says whether it still matches.
- Every split is by real sign (track), never by photo. The locked test is never used to choose between models.
- Run one heavy experiment at a time: the laptop often has only about 2 GB of free memory.

**Submitted since 2026-11-26 (branch `main`): pipeline F**, which is this pipeline plus the zero-aligned digit and the digit templates in the Speed 20 vs 30 decision. See `Techniques/FINAL_CHECK.md` and `Techniques/Techniques.pdf`. This folder's `pipeline/` and `model.joblib` are still the earlier version described below.

**This folder's model** (`train.py`, seed 42, `research/results/train_holdout_cv.json`, details in [5.2](#52-the-shipped-model-locked-test-and-5-folds-trainpy)): 5 folds on 185 signs, accuracy **99.32%**, weighted F1 **0.99295**; locked test of 47 signs (1,410 photos), accuracy **99.86%**, 2 mistakes.

**Research result:** weighted F1 **0.9949** on honest, track-grouped cross-validation. That's about **35 mistakes out of 6,960 images**, averaged over 3 different splits; on 3 further splits it is 0.9942 (40 mistakes).
- On a separate **challenge set of unfamiliar defects** it scores 0.894 (section 7.15). That is the more realistic warning for the hidden test.
- It uses only classical image processing (crop, histogram equalisation, a colour map, HOG, LBP) and classical ML (SVMs with PCA).
- The final model file is **9.6 MB** and takes **about 2 ms per image** on a CPU.
- About 205 variations were tested to get here. They're all listed in [section 7](#7-everything-we-tried-experiment-log).
  - Round 3 (7.10–7.12) added about 75 more: image clean-up, 8 more feature families, 12 more classifiers and a digit-transplant augmentation. **None beat the final pipeline** once checked on the full two-stage pipeline.
  - An open, unguided review (7.13) judged it strong but **not** at the classical limit. Two of its ideas were adopted in round 4 (7.14–7.15): realistic training defects, and letting stage 1's opinion count in the 20 vs 30 decision. Together: 43 → 35–40 mistakes, challenge 0.886 → 0.894.
- The remaining mistakes are mostly images where the defect destroys the information: tiny far-away signs, an occluder over the "2", glare over the whole sign ([section 5.1](#51-what-the-remaining-mistakes-look-like)).

![pipeline](img/pipeline.svg)

---

## 1. The problem in one look

| Label | Sign | Training images | Physical signs ("tracks") |
| :---: | --- | ---: | ---: |
| 0 | Speed limit 20 | 210 | **7** |
| 1 | Speed limit 30 | 2,220 | 74 |
| 2 | No heavy trucks | 2,010 | 67 |
| 3 | Priority at intersection | 1,320 | 44 |
| 4 | Go straight | 1,200 | 40 |

- The images come from the public **GTSRB** dataset. A file like `00001_00012_00007.png` means sign type 1, track 12, frame 7.
- **Each track is one real sign filmed 30 times** as the car drives past, so frames of one track are near-duplicates.
- Sizes range from 25 to 216 px. The sign fills the image except for a margin of about 10%.
- **The training images already contain the brief's defects, drawn in:** dark polygons across the sign (occlusion), large soft white discs (glare), bright streaks, washed-out and very dark frames, blur. Examples are in [section 5.1](#51-what-the-remaining-mistakes-look-like).
- **The hard part is Speed 20 vs Speed 30.** Only the left digit differs, and Speed 20 has just 7 real signs to learn from.
- The score is **weighted F1**: each class's F1, weighted by how many test images that class has.

$$F1_c = \frac{2\,P_c R_c}{P_c + R_c}, \qquad \text{weighted }F1 = \sum_c \frac{n_c}{N}\,F1_c$$

---

## 2. How we measure: split by track, never by image

![grouped cv](img/grouped_cv.svg)

- With a random image split, frame 7 can sit in validation while its twins (frames 6 and 8) sit in training. The model then looks better than it is.
- So every number here uses **`StratifiedGroupKFold`**: 5 folds, grouped by track and stratified by class.
  - Final candidates are repeated with **3 different shuffles**. A change is accepted only if it **helps on every shuffle**.
- Augmented copies are made **only from training-fold images**, so no validation image is ever seen in training.
- **Stress test:** every validation image is also scored after one fake defect: glare, occlusion, blur, noise, darkness or uneven light. The brief says the hidden test set contains such defects.
  - Limits: each image gets one defect from our own generator, and the same damaged copies are reused on every shuffle. The fake occlusion is a strip entering from one edge, while the dataset's own occluders are polygons across the middle. So the stress score measures robustness to *our* defects, not to defects in general.
- Caveat: about 205 variants were compared on these same images, so the final score is slightly optimistic. Gains smaller than about 0.001 (about 7 images) are treated as ties. Round 3 showed why: the best of ~20 specialist variants won by 3 images on the first 3 shuffles and tied on 3 new ones (7.11).

---

## 3. The final pipeline, stage by stage

![regions](img/regions.svg)

### 3.1 Preprocessing
- **Crop a fixed 15% from each edge**, then resize to **48×48** (area interpolation).
  - GTSRB keeps background around the sign, so cutting it lets the sign fill the frame.
- **Global histogram equalisation** of the gray image. It stretches dark or washed-out photos to the full 0–255 range.
- Why not segmentation (finding the sign by colour or shape)? It was tested twice and was **worse both times**: 0.949 vs 0.984, and the ring-aligned digits were also worse. The box jumps between frames, so HOG cells stop lining up. A fixed crop is more stable on this data.

### 3.2 Stage-1 features: shape, colour, texture → 4,544 numbers
1. **Signed HOG on the equalised gray image** (1,800 numbers).
   - HOG = a histogram of edge directions in each 8×8-pixel cell, normalised over 16×16 blocks.
   - *Signed* means 18 direction bins over 0–360°, so a dark-to-light edge differs from a light-to-dark one. That halved "Speed 30 seen as No trucks" mistakes.
2. **Signed HOG on a "redness" map** (1,800 numbers).

$$\text{red}(x,y) = \operatorname{clip}\!\left(3\cdot\frac{R - \max(G,B)}{R+G+B+1},\;0,\;1\right)$$

   - Dividing by the brightness $R+G+B$ makes the map **insensitive to overall brightness**, so a red rim scores about the same in shade and in sun. It does not fix glare, clipped pixels or coloured light.
   - It lights up the red rims (20, 30, trucks and the red-bordered priority triangle) and the red truck symbol. The blue "go straight" sign stays dark.
   - Without it, errors doubled (gray only: 136 vs 68). Other colour spaces (Lab, YCrCb, saturation, a blue map) were all worse.
3. **LBP texture** (Local Binary Patterns, 944 numbers).
   - Each pixel is compared with 8 neighbours on a 5×5 square around it (2 px away straight across, 2.8 px on the diagonals), which gives an 8-bit pattern. This is the square variant of LBP, not the classic circular one that interpolates between pixels.
   - The patterns are counted as 59 "uniform" types in each cell of a 4×4 grid.
   - This captures fine stroke texture, such as digit thickness, that HOG blurs.

### 3.3 Stage-1 classifier
- `StandardScaler` → **PCA to 192 numbers** → **RBF SVM** with `C=10`, `gamma="scale"` and balanced class weights.
- PCA keeps the 192 strongest directions of variation. It doesn't hurt accuracy, and it shrank the model from 47.8 MB to 9.7 MB.
- The RBF SVM won clearly. Logistic regression made 135 errors, k-NN 191, gradient boosting 163, extra trees 208 and a polynomial SVM 73–75, against 68 for the RBF SVM.

### 3.4 Stage 2: Speed 20 vs Speed 30 specialist
- When stage 1 says "20 or 30", a second SVM looks only at the inside of the sign:
  - Zoom the cropped sign to 64×64.
  - Take the **digit band** (rows 20–80%, columns 8–92%) and **equalise** it.
  - Compute HOG (8 px cells) of the **left digit**, the "2" or "3", plus a 24×14 thumbnail of the band.
  - Add fine HOG (4 px cells) and a thumbnail of the **sign centre** ("symbol" features).
- Then `StandardScaler` → PCA 192 → RBF SVM, which gives a **specialist score**.
- **The 20 vs 30 decision weighs two opinions** (adopted in round 4):
  - the specialist score;
  - stage 1's own Speed 20 vs 30 score. A 5-class SVM is ten two-class SVMs, and this is the one trained on Speed 20 and Speed 30 only.
  - A small logistic model weighs them. It is fitted in `train.py` on out-of-fold scores (each score comes from a model that never saw that sign), and the two opinions get about equal weight (in the shipped model −2.83 for stage 1's score and +2.50 for the specialist's). The signs are opposite because stage 1's pair score is positive for Speed 20 and the specialist's score is positive for Speed 30.
  - Before round 4 the specialist decided alone, with a threshold of −0.05. Combining the two cut mistakes from 43 to 37 (7.15).
- These choices cut 20/30 mistakes from 47 to 32 when the step was tested alone.

### 3.5 Training data
- **Speed 20 copies ×10:** small rotation (±8°), scale (0.92–1.08), shift (±4%), gamma (0.6–1.6) and an occasional light blur.
- **One "defect" copy of every image** (`pipeline/augment.py`, `training_defect`):
  - Half the time it is one of the original six: soft glare, an occluding strip from the edge (10–25% of the sign), focus or motion blur, noise, darkness, or a lighting ramp.
  - Otherwise it is one of the round-4 "realistic" defects, which copy what the dataset's own defects look like:
    - a dark polygon across the centre;
    - thin dark bars;
    - a hard, clipped glare disc;
    - a low-resolution copy (shrunk to 14–24 px and enlarged again);
    - low resolution plus glare, noise or uneven light.
  - Defect copies don't change the clean score much. But without any, the damaged-image score drops from 0.975 to 0.936. The realistic ones raise the challenge score (blob occluders 84 → 89%, glare 95 → 97%).
- **Multi-crop copies:** every image again with a 12% and an 18% crop, so a slightly looser or tighter frame is handled. They never move the sign, so **off-centre signs remain a weak spot** (about 63%, section 5).
- The shipped model trains on the 5,550 photos outside the locked test: 5,550 originals + 1,800 Speed 20 copies + 5,550 defect copies + 11,100 crop copies = **24,000 training rows**. (Research runs on all 6,960 images used 29,940.)

![ablation](img/ablation.svg)

---

## 4. Main alternatives and why they lost

| Stage | Alternatives tried | Why the chosen one won |
| --- | --- | --- |
| Locating the sign | colour-blob crop, red-ring ellipse fit, Hough-circle crop | fixed 15% crop is more stable (0.984 vs 0.949; Hough 122 vs 62 errors, it fires inconsistently) |
| Image clean-up | grey-world colour balance, retinex (colour and gray), glare inpainting, unsharp mask, non-local means, Wiener deblurring | none helped: they also alter clean images, and HOG's block normalisation already absorbs lighting changes |
| Contrast | none, CLAHE (3 tile sizes), percentile stretch, gamma | global equalisation: fewest errors |
| Noise removal | median, bilateral, Gaussian, non-local means | all added errors; HOG already averages over cells |
| Colour | Lab, YCrCb, HSV saturation, blue map, colour histograms | redness map: right cue, brightness-independent |
| Shape | HOG 4/6 px cells, 12/18 bins, sizes 32–64 px; Hu moments, contour shape, Canny density | 8 px cells at 48 px; signed 18 bins in the final |
| Texture | LBP radius 1/2/3, grids 2/3/4/6, sqrt; Gabor bank, GLCM (Haralick), DCT | LBP radius 2, 4×4 grid (the rest tie when added, and are far worse alone) |
| Keypoint descriptors | dense SIFT grid, bag of visual words (SIFT + k-means) | HOG is better and simpler; bag of words keeps only which quadrant each patch is in |
| Classifier | linear SVM, poly SVM, logistic, k-NN, extra trees, boosting, LDA, LDA + k-NN, QDA, naive Bayes, random forest, AdaBoost, nearest centroid, ridge, one-vs-rest SVM | RBF SVM: nothing is clearly better on the mistakes stage 2 can't fix (one-vs-rest SVM ties, 12 vs 13; LDA 20, forest 77) |
| Model size | no PCA, PCA 96/128/384, whitening | PCA 192: same accuracy, 5× smaller |
| Hard pair | 3-class specialist, ring alignment, raw pixels, many band settings; digit LBP / zoning / Gabor / Hu; whole-sign features; 7 other classifiers | binary RBF SVM on equalised digit + symbol (32 pair errors; nothing beat it) |
| Speed 20 data | jitter ×0/3/5/10, digit transplant (paste a real "2" into Speed 30 signs) | jitter ×10; transplants made it worse (40 vs 32 pair errors) |
| Ensembles | 3-model vote (best combo from screening); fixed SVM + LDA + forest vote; one SVM per feature block | no gain shown: the searched one's gain is unproven (best of ~3,600 tries), the fixed ones lost |

### 4.1 Each feature family on its own

![feature families](img/families.svg)

- **HOG (edge directions in cells) is the strongest single cue.** Gray HOG alone makes 111 errors.
- **The redness map is weak alone (215) but fixes what gray misses.** Together they make 65; adding LBP gives the final 62.
- **Coarse descriptors lose.** Gabor (4×4 grid, 128 numbers), GLCM (2×2, 240), DCT (low frequencies, 100), edge density (6×6, 36) and Hu moments keep only a rough layout. Signed HOG keeps 18 edge directions for each 8×8-px cell (36 cells, counted in 25 overlapping blocks: 1,800 numbers). The stroke-level difference between a "2" and a "3", or a truck and a car, survives only at that finer level.
- **Bag of visual words is worse than the same SIFT patches kept in a fixed grid** (820 vs 234 errors). It keeps only which quadrant each patch is in, and these signs are already aligned by the crop, so exact position is useful information.
- **Caveat:** every family got the same scaler, PCA 192 and RBF SVM. This compares these configurations, not each method at its best.
- **Raw pixels (548)** show how much the hand-designed features add.

### 4.2 Why no neural networks at all
- The brief forbids deep learning and pretrained networks.
- Even a small multi-layer perceptron (an MLP, a shallow neural network) was **not tried**. Arguing that it is "classical" is not worth the risk of disqualification, and the SVM already leaves little room.

---

## 5. Final scores (track-grouped CV)

| Pipeline | Weighted F1 per shuffle | Mistakes (mean) | Damaged images (F1) | Challenge set (F1) |
| --- | --- | ---: | ---: | ---: |
| Before the sweep (P0), shuffles 0–2 | 0.9921 / 0.9919 / 0.9911 | 57.7 | 0.978 | – |
| P3 (final until round 4), shuffles 0–2 | 0.9938 / 0.9941 / 0.9937 | 42.7 | 0.983 | 0.886 |
| **Final (P3 + round 4), shuffles 0–2** | **0.9947 / 0.9949 / 0.9952** | **35.0** | **0.983** | **0.894** |
| P3, new shuffles 3–5 | 0.9932 / 0.9939 / 0.9939 | 43.7 | 0.983 | 0.885 |
| **Final, new shuffles 3–5** | **0.9941 / 0.9942 / 0.9944** | **40.0** | **0.983** | **0.895** |

The final pipeline makes fewer mistakes than P3 on every one of the 6 shuffles, and scores higher on the challenge set on every one.

Confusion matrix of the final pipeline, **summed over shuffles 0–2** (each image counted 3 times, rows = true, columns = predicted):

| true \ pred | 0 | 1 | 2 | 3 | 4 | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** Speed 20 | 583 | 44 | 3 | 0 | 0 | 92.5% |
| **1** Speed 30 | 27 | 6615 | 18 | 0 | 0 | 99.3% |
| **2** No trucks | 1 | 4 | 6022 | 0 | 3 | 99.9% |
| **3** Priority | 2 | 3 | 0 | 3955 | 0 | 99.9% |
| **4** Straight | 0 | 0 | 0 | 0 | 3600 | 100% |

Per-class scores from the same matrix:

| Class | Images | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| 0 Speed 20 | 210 | 95.1% | 92.5% | 0.938 |
| 1 Speed 30 | 2,220 | 99.2% | 99.3% | 0.993 |
| 2 No trucks | 2,010 | 99.7% | 99.9% | 0.998 |
| 3 Priority | 1,320 | 100% | 99.9% | 0.999 |
| 4 Straight | 1,200 | 99.9% | 100% | 1.000 |
| **All** | **6,960** | | **accuracy 99.50%** | **weighted 0.9949** |

- Accuracy on damaged images (our own fake defects, see the limits in section 2), by defect: uneven light 99.3%, occlusion 99.3%, dark 98.7%, blur 98.3%, noise 97.4%, glare 97.0%.
- **On the challenge set** (unfamiliar defects, 7.15):
  - Off-centre signs 64% and heavy JPEG 77% are the weak spots; neither is in the training recipe.
  - Blob occluders 89%, two defects combined 90%; everything else 96–98%.
- **The headline depends on the class mix.** Keeping each class's behaviour the same but making the 5 classes equally common gives weighted F1 **0.983** instead of 0.995, because Speed 20 (the weakest class) would then count far more. The hidden test's class mix is unknown.
- The remaining weak spot is **Speed 20 read as 30**: about 7% of Speed 20 images (9% before round 4).
  - With only 7 real Speed 20 signs, this number has a wide margin of error.
- Re-running a configuration gives identical numbers (P3: 7.7, 7.11 and round 4), so the evaluation is reproducible.

### 5.1 What the remaining mistakes look like

All 37 out-of-fold mistakes of the final pipeline (shuffle 0, `research/results/confirm4c.json`). Caption: true > predicted, then the track (physical sign) number.

![errors](img/errors.jpg)

- **They come from few signs, but from every Speed 20 sign.** 22 of 232 physical signs cause all 37 mistakes, including all 7 Speed 20 signs.
- **Many fail every time.** Across shuffles 0–2, 47 different images fail at least once and 26 fail every time (P3: 55 and 31).
- **They are small, far-away images.** 34 of 37 are smaller than the median image (43 px). At about 28 px, the "2" and the "3" are only a few pixels wide.
- **Speed 20 read as 30 (14):** in about 9 of them (counted by eye), a dark occluder that is part of the dataset image lies across the "2". The defect hides the only thing that differs.
- **Speed 30 read as 20 (11):** a blurred, washed-out sign (track 14, 3 frames), very dark frames with bright streaks, and the first, tiniest frame of otherwise easy signs.
- **Speed 30 read as trucks (6), and the rest:** frames where large white glare blobs cover almost the whole sign, or nearly black frames.
- **Small images fail about 10 times as often:** 1.0% of images under 43 px vs 0.1% of larger ones. Size goes together with distance, blur and defect strength, so this is a link, not proof of the cause.
- Many of these look like lost information (the digit is covered or washed out), but some still show a readable digit. Whether they are recoverable has not been tested; a blind test, people labelling them without seeing the answer, would show it. Round 3 (7.10) tried more than 70 alternatives, and none fixed them.

### 5.2 The shipped model: locked test and 5 folds (`train.py`)

`train.py` locks 20% of the real signs as a test (47 of 232, balanced by class, seed 42), runs 5 grouped folds on the other 185 signs, then trains `model.joblib` on those 5,550 photos and scores the test once. Results: `research/results/train_holdout_cv.json`.

| Set | Photos | Accuracy | Weighted F1 | Mistakes |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 1,110 | 99.82% | 0.99817 | 2 |
| Fold 2 | 1,110 | 99.73% | 0.99732 | 3 |
| Fold 3 | 1,110 | 99.28% | 0.99273 | 8 |
| Fold 4 | 1,110 | 99.37% | 0.99350 | 7 |
| Fold 5 | 1,110 | 98.38% | 0.98303 | 18 |
| **5 folds, average** | 5,550 | **99.32%** | **0.99295** | 38 |
| **Locked test** | 1,410 | **99.86%** | **0.99858** | 2 |

- **30 of the 38 fold mistakes are Speed 20 against 30.** Fold 5 trains on only 4 real Speed 20 signs.
- **The test holds only one real Speed 20 sign**, and its 47 signs took part in the earlier experiments (section 7). It is a check of this fit, not a truly unseen score. A new test chosen by rule (2 Speed 20 signs, balanced by damage kind, the one angled sign included) was locked on 2026-11-16: `research/splits/locked_test.json`, with 3 frozen fold shuffles in `research/splits/folds.json` and today's pipeline scored on those folds in `research/results/newfolds_baseline.md` (26 / 29 / 29 mistakes on 5,550 photos). On 2026-11-20 the user unsealed it for the pipeline comparison (`comparison/`, `AbdallahComparison.pdf`, `Comparison.pdf`; `Exploration.pdf` scores its candidates on it too): a model trained on all 185 other signs makes 8 mistakes on its 1,410 photos (99.43%), all 8 on Speed 20; its 3 fold shuffles give 29 / 29 / 30 mistakes there (the small gap to 26 / 29 / 29 comes from the random training copies being drawn once for all splits).
- **Reproducible:** re-running `train.py` on 2026-11-16 gave the same answer for every one of the 5,550 fold photos and 1,410 test photos. The re-trained model's internal numbers differ around the 5th decimal (the PCA step uses multi-threaded maths whose rounding varies), which changed no answer. `pipeline/pipeline.ipynb` repeats the run and checks this.

---

## 6. Files

Two parts: **what runs at grading time** (top level and `pipeline/`) and **how it was chosen** (`research/`). Research code imports the pipeline, never the other way round.

```
Abdallah/
├── predict.py           grader entry point: --input-dir, --output-csv
├── train.py             locks 20% of signs as a test, 5 folds on the rest, trains model.joblib on the rest
├── model.joblib         the final model, 9.6 MB
├── requirements.txt     the 5 packages, pinned to the versions the model was trained with
├── pipeline/            the final pipeline only
│   ├── pipeline.ipynb   every file below + train.py + predict.py in one explained notebook
│   ├── config.py        every setting in one place (crop, sizes, C, PCA, copies)
│   ├── images.py        read an image, crop the border, the redness map
│   ├── features.py      stage-1 features (whole sign) and stage-2 features (digits)
│   ├── classifier.py    TwoStageSignClassifier: two scaler → PCA → SVM pipelines + the 20/30 combiner
│   ├── augment.py       Speed 20 jitter, the 6 original defects and the realistic ones
│   ├── data.py          loads the training set (zip or folder) with track ids
│   └── training.py      augmented copies, parallel feature extraction
├── research/            how the choices were made (not used at grading time)
│   ├── evaluate.py      full two-stage grouped CV + stress test
│   ├── experiments.py   named full-pipeline comparisons (results/confirm*.json)
│   ├── sweep.py         fast one-factor-at-a-time screening (results/sweep_*.json)
│   ├── methods.py       round-3 alternatives: clean-up, other features and classifiers, transplant
│   ├── challenge.py     the frozen challenge set of unfamiliar defects (round 4)
│   ├── variants.py      every feature set the experiments name (old ones kept exactly as run)
│   ├── cascade.py       the two-stage classifier with every option that was tried
│   ├── error_gallery.py contact sheet of the images still classified wrong
│   ├── notebooks/       one explained notebook per piece of research (start at 00_index.ipynb)
│   └── results/         all result files
└── Docs/                this report (agents.md) and its figures
```

Run from the `Abdallah` folder:

```bash
python predict.py --input-dir test_images --output-csv predictions.csv
python train.py --data "<Training Set folder or zip>"
python -m research.sweep --data "<Training Set>" --stage features3 --tag myrun
python -m research.experiments --data "<Training Set>" --which confirm3 --seeds 3
```

- `model_v1_old_pipeline.joblib` (local only, not committed, 47.8 MB): the very first model. It cannot run with the current code.
- Also local only, not committed: `model_before_holdout.joblib` (10.0 MB, the model trained on all 6,960 images on 2026-10-29, before the locked test existed) and `model_before_retrain_20261029.joblib` (10.0 MB, the round-4 model before that retrain).
- `predict.py` only reads files ending in `.png` (lowercase, as the brief says). It writes `file_name,class` with integer labels. A broken image gets label 1 instead of crashing, and the run ends with a warning saying how many images that happened to, so a systematic failure can't hide.
- Reorganising into `pipeline/` and `research/` changed no numbers: the features are byte-identical on 498 checked images, and the retrained model gives the same label as before on all 6,960 images and their 6,960 damaged copies.
- Checked grader-style (Python 3.13, same package versions, run from another folder, twice):
  - Folder with 51 real signs plus junk: `.DS_Store`, `Thumbs.db`, `.jpg`, `.txt`, `UPPER.PNG`, `y.png.bak`, and a sub-folder named `folder.png`. Only the 59 files ending in lowercase `.png` got a row.
  - A corrupt PNG and an empty PNG got label 1 and a warning; no crash.
  - Gray, transparent, 16-bit and 2×2 images, a name with a comma (written quoted) and an Arabic name all worked.
  - Both runs were byte-identical. 56/56 known labels correct (these are training images, so this checks wiring, not accuracy).
  - About 8 s in total for 59 files; most of it is loading the compressed model.
- The pinned versions all have Linux wheels for Python 3.13 on PyPI (checked); the install itself was not run in a clean Linux environment.

### Open items
- **The repo root is not wired to this pipeline yet** (a team decision). The grader runs the root `predict.py`, which is still the course template with a mock model. The root `requirements.txt` is a 27-package list with OpenCV 5 and numpy 2.5, not the versions this model was trained with. To submit this pipeline, the root needs:
  - a `predict.py` that runs this one, e.g. `runpy.run_path("Abdallah/predict.py", run_name="__main__")`, resolving the path from the script's own folder;
  - a `requirements.txt` with the 5 pins in `Abdallah/requirements.txt`.
  - That setup was tested tonight: from a fresh clone it gave byte-identical output.
- Phase 0 (26 Nov) is the first real install on the grader. Check its log for the `pip install` step.
- The brief lists model files as part of the root layout. If the team wants that literally, copy or move `model.joblib` and point `predict.py` at it.

---

## 7. Everything we tried (experiment log)

How to read this:
- **Errors** = wrong images out of 6,960, using track-grouped cross-validation. Lower is better.
- ✅ = kept, ❌ = worse or no gain, ➖ = a tie (kept the simpler option).
- "Screening" rows test **stage 1 only** with 1 shuffle (base = 68 errors). "Pair" rows test **only the Speed 20 vs 30 step**, on true 20/30 images (base = 47 errors).

### 7.1 First pass (in memory, before the code existed)
- HOG on the whole image, RBF SVM: weighted F1 0.957 (base).
- Linear SVM instead of RBF: 0.956 ➖
- Crop the border 8 / 10 / 12 / 15%: 0.977 / 0.977 / 0.980 / **0.984** ✅ (15%)
- Contrast at 10% crop: none 0.977, CLAHE 0.971 ❌, **global equalisation 0.979** ✅
- HSV colour histogram added: 0.972 ❌
- HOG at 64 px: 0.979 ❌
- Crop around the coloured blob (segmentation): 0.949 ❌ (the box jumps between frames)
- HOG with 6 px cells and 12 bins: 0.984 ➖. Two HOG scales: 0.983 ❌
- **HOG on the redness map added: 0.989** ✅ (Speed 30 → trucks mistakes 35 → 13)
- Speed 20 copies ×10: 0.990 ✅
- Digit-only specialist for 20 vs 30: pair errors 47 → 32 ✅
- Raw-pixel digit features: worse ❌

### 7.2 Full pipeline table (3 shuffles where stated)
- A stage 1 only: 73 errors
- B + Speed 20 copies: 66 ✅
- C + defect copies: 69, but the noisy-image score jumps 0.85 → 0.95 ✅ (robustness)
- D + stage-2 specialist: 57 ✅
- E + tuned threshold: 54 ➖ (no-threshold version later scored the same)
- F + multi-crop copies: 63 → 58 on the same folds ✅
- Test-time averaging of 3 crops: no gain ❌
- Red-ring alignment of the digits: worse (pair errors about 50 → 55) ❌
- SVM C × gamma grid: flat (0.9905–0.9910) ➖

### 7.3 Recheck round (after reviewing the brief with Codex)
- 3-class specialist for 20/30/trucks: 80 errors vs 61 ❌
- Same, with digit features: 142 ❌
- Linear SVM for stage 1 (much smaller model): 88 / 98 ❌
- **PCA to 192 numbers before the SVM: 55.5** ✅ (as good, and makes the model far smaller)
- PCA to 128: 58 ➖
- Specialist on symbol features: 54.5 ➖. On digit + symbol: 51 ➖ (later superseded)
- 64 px HOG for stage 1: 57 ➖

### 7.4 Sweep round 1: stage 1 (screening, base 68 errors)
- Crop 10 / 12 / **18** / 20%: 86 / 78 / **63** / 68 ➖ (18% is a tie)
- Size 32 / 40 / 56 / 64 px: 80 / 74 / 77 / 68 ❌
- Contrast: none 85, CLAHE 74 / 80 / 70, percentile stretch 84, gamma 80 / 90 ❌ (equalisation stays)
- Denoise median / bilateral / Gaussian: 81 / 73 / 78 ❌
- HOG 6 px cells 69, 4 px cells 79, 12 bins 70, 18 bins 72 ❌
- **Signed HOG, 18 bins: 65.** Speed 30 → trucks mistakes 14 → 5 ➖ (sent to round 2)
- Colour channels: gray only 136 (!), + blue 113, Lab a 112, Lab a+b 107, red + Lab 94, YCrCb 104, red + saturation 82 ❌ (the redness map is the right colour cue)
- **LBP texture, radius 2, 4×4 grid: 57** ✅. Radius 1: 63. 2×2 grid: 80.
- Spatial colour histogram 67–72, ink projections 65, small thumbnail 65 ➖
- PCA 96 / 384 / none: 74 / 71 / 74. Whitening 101 ❌. No scaler 73. Row L2-norm 68 ➖
- C = 3: 64 ➖. C = 30: same as C = 10. Gamma ×0.5: 65 ➖. Gamma ×2: 76 ❌
- Class weights (none, balanced, square-root, Speed 20 ×0.5 / ×2): all 68. They make no difference here.
- Other classifiers: polynomial SVM 73–75, logistic regression 135, k-NN 191, extra trees 208, gradient boosting 163 ❌
- Speed 20 copies 0 / 3 / 5 / 10: 67 / 63 / 65 / 68 ➖
- Milder jitter 69. Defect copies 0 / 2: same clean score, but 0 copies drops the damaged-image score 0.975 → 0.936 ✅ (keep 1)
- Extra mild jitter copy of every image: 68 ➖

### 7.5 Sweep round 1: Speed 20 vs 30 step (pair errors, base 47)
- **Equalise the digit band: 37** ✅
- Add symbol features 39, 8 px cells 43, zoom 80 px 44 ✅ (partly)
- Zoom 48 px 54, whole band 47, 4+8 px cells 48, 12 bins 51, no thumbnail 50, bigger thumbnail 46, tighter / looser band 48 / 52, CLAHE 49, area resize 53, crop 12 / 18% 49 / 48 ❌
- Combos: equalise + symbol 36, + 8 px cells 35, + zoom 80 37, **equalise + 8 px cells + symbol: 32** ✅ (new digit stage), equalise + zoom 80 + symbol 33, whole band + 8 px cells 34

### 7.6 Sweep round 2: stage 1 on top of LBP (screening, base = 57 errors)
- Signed HOG on red only 59, on gray only 63, on both 62 ➖ (but it was the winner in the full pipeline, see 7.7)
- LBP radius 3: 56, 3×3 grid 59, 6×6 grid 56, square-rooted LBP 53 ➖
- LBP weight ×0.75 / ×1.5: 59 / 59 ➖
- Red-HOG weight ×0.5 / ×2: 61 / 79 ❌
- Crop 18%: 58, C = 3: 56 ➖

### 7.7 Full-pipeline confirmation (3 shuffles each, mean mistakes)
- P0 old pipeline (PCA 192, old digit stage): 57.7, weighted F1 0.9917
- P1 + new digit stage: 52.3 (0.9925) ✅
- P2 + LBP: 48.3 (0.9930) ✅
- **P3 + signed HOG: 42.7 (0.9939)** ✅ **final**. Better than P0 and P2 on every shuffle, and better on damaged images too.
- P4 P3 + square-root LBP: 42.7 ➖
- P5 signed HOG on red only: 44.0 ➖
- P6 P3 without threshold tuning: 44.0 ➖
- P7 P3 with C = 3: 43.0 ➖

### 7.8 Ensemble check
- Several screening variants make *different* mistakes. The best 3-model vote found reached 46 vs 53 for the best single model.
- ❌ Not used. That trio was the best of ~3,600 combinations, so its gain is unproven: picking the best of that many is expected to look good by chance. It would also triple the model size and run time and make the code harder to change in the 2-hour task. Codex agreed.

### 7.9 Engineering notes found along the way
- OpenCV CLAHE objects are not safe to share between threads, so they're now created per image.
- Python crashed when several models trained at once on small feature sets (under 1,000 numbers). The likely cause is scikit-learn's automatic PCA solver choice, so it's now fixed to the "randomized" solver. No crashes since.
- Class weights and C ≥ 10 gave exactly the same error counts. The likely reason is that the training data is almost perfectly separable at that point. That's not proven.

### 7.10 Round 3: more classical methods (screening)
Same protocol as 7.4: one shuffle, stage 1 only (base = final P3 features, **62 errors**) or the Speed 20 vs 30 step only (base = final digit features, **32 pair errors**). Code: `research/methods.py`, stages `clean3`, `features3`, `families3`, `model3`, `features2c/2d`, `augment3/2c` in `research/sweep.py`.

**A new way to read stage-1 numbers.** Stage 2 re-decides every image that stage 1 calls "20" or "30". So stage-1 mix-ups *between* 20 and 30 don't reach the final answer. What counts is the mistakes stage 2 can't fix (called "outside the pair" below). The base makes 62 errors, but only **13** are outside the pair.
- This is a guide, not an exact score. Stage 1 also decides *which* images reach the specialist, so two variants with the same outside-the-pair count can still end with slightly different final scores (Codex review, 7.12). Leaders were therefore checked on the full pipeline (7.11).
- Screening also uses one shared recipe for everything (scaler, PCA 192, no multi-crop, no threshold tuning). So a ❌ rejects that configuration, not the whole method. Example: the random forest went from 177 to 70 errors just by skipping PCA. AdaBoost was not re-tried without PCA.

Image clean-up and locating (errors / outside the pair):
- Grey-world colour balance 69 / 18, colour retinex 77 / 30, gray retinex 74 / 23 ❌
- Glare inpainting 83 / 15 ❌. After fixing a bug the Codex review found (the 25% size limit was checked before the mask was grown): 70 / 12 ❌. It also fires on clean images (37 of 106 checked), because bright white paint looks like glare.
- Unsharp mask 62 / 14 ➖. Wiener deblurring 77 / 15 ❌. Non-local means denoising 177 / 110 ❌ (likely because it flattens thin strokes on these small images; not checked).
- Hough-circle crop 122 / 49 ❌. In a 106-image spot check it found a circle in 65 of 81 round signs, but also in 12 of 25 triangles. The crop scale then changes from image to image, which is what the fixed crop avoids.

Feature blocks added to the final features (errors / outside the pair):
- Gabor bank 54 / 12, black-hat HOG (thin dark strokes) 54 / 13, Canny edge density 61 / 12, GLCM 59 / 13, DCT 60 / 13, Hu + contour shape 62 / 13, dense SIFT 63 / 14 ➖
  - The gains are almost all 20 → 30 mix-ups, which stage 2 re-decides anyway. Full-pipeline check in 7.11.
- Same blocks up-weighted to count as much as one HOG channel ("equal share"): 57–69 / 11–16 ➖ or ❌
- HOG of the redness map after a morphological closing: 64 / 10 ➖

Each family alone (chart in 4.1): HOG gray + redness 65, LBP 104, gray HOG 111, redness HOG 215, dense SIFT 234, Gabor 449, DCT 528, raw pixels 548, bag of words 820, GLCM 904, Canny 1,587, colour histogram 1,673, Hu + shape 2,032.

Classifiers on the final features (errors / outside the pair):
- LDA 57 / 20, LDA + 5-NN 56 / 19 ❌. Fewer 20 → 30 but more of the mistakes that matter, and weaker on damaged images (0.972 vs 0.978).
- One-vs-rest SVM 65 / 12, square-root features then standardised 62 / 16, fixed vote of SVM + LDA + forest 66 / 14 ➖
- True Hellinger map (square root, no standardising, as the Codex review suggested): 66 / 16, weaker on damaged images (0.976 vs 0.978) ❌
- Ridge 81 / 18, one SVM per feature block 70 / 22, forest on raw features 70 / 24 ❌
- QDA 112, forest on PCA 177, AdaBoost 206, nearest centroid 299, naive Bayes 798 ❌

Speed 20 vs 30 step (pair errors, base 32):
- Digit LBP 32, zoning 32, Gabor 33, Hu moments 33 ➖. Equal share: 35 / 34 / 35 / 30 ➖
- Other classifiers: polynomial SVM 37, k-NN 50, AdaBoost 60, forest 61, LDA 69, logistic 107, naive Bayes 257 ❌
- The specialist also sees the whole sign: all P3 stage-1 features 31, Gabor 32, gray HOG 33 ➖. **Black-hat HOG of the whole sign 27** (and better on damaged images, 0.979 vs 0.978). It passes the screening bar (5 fewer), so it went to the full-pipeline check in 7.11.
- **Digit transplant** (a real "2" pasted into Speed 30 signs, contrast-matched, `research/methods.py` → `transplant`): ×5 40, ×10 40, both directions 41, instead of jitter 34 ❌
  - A transplant is used only when both its signs are in the training fold, so in each fold only about 80% survive. "×5" is really about ×4.
  - Speed 20 recall did not improve (20 → 30 stayed at 14–16). Only Speed 30 got worse.
  - One likely reason: the problem is how varied the "2" itself looks across signs, and a pasted "2" doesn't add new "2"s. Other explanations were not ruled out: visible seams, imperfect alignment, low-quality donor images, or a different stroke size between signs.
- In stage 1 the same transplants look good (62 → 47–52 errors, damaged images 0.978 → 0.981). But the mistakes outside the pair barely move (13 → 11–13). The gain is 20/30 swaps that stage 2 overrides. Full-pipeline check in 7.11.

![round 3 summary](img/round3.svg)

### 7.11 Round 3: full-pipeline confirmation (3 shuffles, mean mistakes)
Same 3 shuffles as 7.7, whole two-stage pipeline, multi-crop training (`research/experiments.py`: confirm3, 3b, 3c).
- P3 final, re-run: **42.7** (0.9939). Identical to 7.7, so the run is reproducible.
- Q1 + Gabor in stage 1: 42.3 ➖. Q2 + black-hat HOG in stage 1: 42.3 ➖. Q3 HOG on closed redness: 43.0 ➖
  - The 20/30 mix-ups were unchanged (17.3 and 14.3 in all three). This confirms the reading in 7.10: their screening gains were 20/30 swaps that stage 2 overrides.
- Q4 transplants in stage-1 training only: 42.7 ➖ (identical mistakes on every shuffle).
- **Q5 specialist + black-hat HOG of the whole sign: 39.7** (0.9943). Per shuffle 40 / 41 / 38 vs 43 / 41 / 44, damaged images unchanged (0.983).
  - Better on 2 shuffles, tied on 1. Each shuffle it fixes 8–10 images and breaks 4–8 others.
  - It was the best of ~20 specialist variants screened, so part of the gain may be search luck.
  - **Re-checked on 3 new shuffles** (`confirm3d`, shuffles 3–5): Q5 44.0 vs P3 43.7 ➖ (49 / 42 / 41 vs 47 / 42 / 42).
  - Over all 6 shuffles: better on 3, tied on 2, worse on 1. The first gain did not repeat: **no demonstrated improvement**. The likely reason is luck of picking the best of ~20 variants. ❌ Not adopted.
  - New shuffles re-split the same 232 signs. They test stability, not new data. Only the hidden test set is truly independent.

- **Q6 local ternary patterns (LTP, threshold 5) instead of LBP: 42.0** ➖ (42 / 41 / 43 vs 43 / 41 / 44). Never worse, but under one image better on average. Blur and noise accuracy rose by about 0.1 point. Far below the 7-image tie level, so not worth a retrain.
- Q7 local phase quantisation (LPQ, 7×7) instead of LBP: 43.0 ➖ (42 / 42 / 45). Blur 98.5% vs 98.4%, noise 97.5% vs 97.9%.
- Q6 and Q7 were suggested by the Codex review (7.12), each with one setting fixed in advance from the original papers, not tuned.

**Round 3 verdict: the final pipeline (P3) stays unchanged.** Every alternative tied or lost once checked properly. The one that looked better did not hold up on new shuffles.

### 7.12 Independent review (Codex, gpt-6-astra, high reasoning)
Two read-only reviews: one of the round-3 code, one of the code plus every number above. Each claim was checked against the code before acting on it.

Confirmed and fixed:
- **The model file was not committed**, so a fresh clone would crash. It is committed now.
- **Glare inpainting** checked its size limit before growing the mask. Fixed and re-run (83 → 70 errors, still worse than none).
- **"Hellinger" was the wrong name** for square root plus standardising. Renamed; the true version was run (66, worse).
- **The report overstated "position is lost"** for Gabor, GLCM, DCT and bag of words. They keep a coarse layout. Rewritten in 4.1.
- **"Outside the pair" is a guide, not an exact score.** Noted in 7.10; the leaders had already been checked on the full pipeline.
- **Screening rejects configurations, not whole methods.** For example, the forest improved from 177 to 70 errors without PCA. Caveat added.
- **Result files did not record which shuffles they used.** They do now (`shuffle_seeds`), and the older round-3 files were annotated from their command lines.
- **`predict.py` could hide a systematic failure** behind label 1. It now reports how many images fell back.
- Two docstrings were wrong: Gabor returns magnitude, not energy, and the Hough crop has no triangle check.

Suggested by the review and tried: local ternary patterns and local phase quantisation instead of LBP, both ties (7.11).

Not acted on, with the reason:
- **Additive χ² SVM:** the expanded features need about 3 GB more memory than this machine had free.
- **Model file at the repo root:** the brief lists it in the root layout. The root is not wired to this pipeline yet (a team decision), so this is an open item (section 6).
- **Uppercase `.PNG`:** the brief says names ending in `.png`, so only those are read.

The review's conclusion matched: keep P3 unchanged, and nothing in the numbers looked implausible.

### 7.13 Open review: "is this the best classical result?" (Codex, gpt-6-astra, high reasoning)
Codex got the brief, the data facts, every raw result, the code and the error gallery, but no conclusions. It was asked to judge freely and propose unconventional ideas. Every number it quoted was checked and is correct.

**Its verdict:** a strong pipeline with diminishing returns, but **not** at the classical limit. It expects small further gains on images like these, and the bigger open question is robustness to *different* defects in the hidden set. It was "roughly 80% confident" in this, as expert judgment.

**Evidence it found that we had not stated** (now in sections 2 and 5):
- Images under 43 px fail about 10× as often as larger ones (1.1% vs 0.1%).
- All 7 Speed 20 signs have at least one mistake.
- 31 images fail on every shuffle.
- With equally common classes, the same model would score 0.980, not 0.994.
- Our fake occlusion (an edge strip) does not look like the dataset's own occluders (polygons across the middle).
- The same damaged copies are reused on every shuffle.

**Its top 5 next experiments (not yet run):**
1. **More realistic defects in training:** occluders across the middle and thin diagonal ones, clipped glare, blur then downsampling, occasional combinations. Same number of copies. Judge them on a separate, pre-defined challenge set, not on the generator used for training.
2. **Average the specialist's score over the 12%, 15% and 18% crops** at prediction time. The model already trained on all three; no retraining needed.
3. **Let stage 1's opinion count in the 20 vs 30 decision.** A tiny logistic model combining both stages' scores, trained only on out-of-fold scores.
4. **A digit template matcher:** "which digit could have produced these pixels after blur and occlusion", allowing small shifts and ignoring badly matching patches. The most unusual idea, and the costliest to build and defend.
5. **One fixed, pre-declared blend** of the current specialist and the black-hat one, since they fail on different images.

Further ideas: low-resolution copies made from clearer frames of the same training signs; separate PCA per feature block in the specialist; a careful "speed sign vs truck" rescue for the 6 Speed 30 → trucks mistakes.

**What it said is weak in our process:**
- The validation images are used up after ~205 comparisons. New shuffles test stability, not new data.
- "Better on every shuffle" and "under 7 images is a tie" are rules of thumb, not real uncertainty estimates.
- The stage-2 threshold maximises 20/30 accuracy, not the full weighted F1. It agreed this matters little (about 1.3 images).
- It also corrected some wording, now fixed in this report: LBP is the square variant; transplants and the searched ensemble are "unproven", not "proved luck"; "lost information" is a judgment that would need a blind test.

**Its single most important change:** wire the repo root to this pipeline before Phase 0 (team decision, section 6). For the model itself, the realistic-defect training in idea 1.

### 7.14 Round 4 plan, fixed before running (ideas 1–3 from 7.13)
Written and committed **before** any round-4 result existed, so the test cannot be tuned towards.
- **Challenge set** (`research/challenge.py`): one realistic defect per image, 9 types, about 773 images each.
  - Types: blob occluder across the centre, branches, specular glare, far-away shrink, JPEG, colour cast + fog, rain streaks, off-centre framing, two defects combined.
  - It uses different generators from training. Four of the types (JPEG, fog, streaks, off-centre) appear in no training recipe at all.
- **Ideas tested**, each alone, on the full pipeline with shuffles 0–2:
  - Idea 1: realistic training defects, at the same number of copies.
  - Idea 2: specialist score averaged over the 12 / 15 / 18% crops.
  - Idea 3: stage-1 and stage-2 scores combined by a small logistic model trained on out-of-fold scores.
- **Adopted only if:**
  1. Its main target improves on every shuffle. For idea 1 that is challenge weighted F1; for ideas 2–3 it is clean-image mistakes, by at least 3 on average.
  2. Nothing else gets materially worse: clean mistakes at most +3, challenge and old-stress F1 at most −0.002.
  3. It holds on new shuffles 3–5.

### 7.15 Round 4 results (plan in 7.14; `research/results/confirm4*.json`)
Shuffles 0–2, full two-stage pipeline. Mistakes are out of 6,960; "challenge" is the frozen challenge set, weighted F1.

| Config | Mistakes per shuffle | Challenge F1 per shuffle | Old stress F1 | Rule check |
| --- | --- | --- | --- | --- |
| P3 (current) | 43 / 41 / 44 | 0.885 / 0.887 / 0.887 | 0.983 | baseline (identical to 7.11) |
| 1 Realistic training defects | 44 / 41 / 41 | 0.891 / 0.893 / 0.893 | 0.983 | ✅ challenge up on every shuffle (+0.006) |
| 2 Specialist averaged over 3 crops | 44 / 46 / 41 | 0.884 / 0.884 / 0.886 | 0.983 | ❌ no gain |
| 3 Stage-1 + stage-2 scores combined | **37 / 38 / 36** | 0.888 / 0.887 / 0.887 | 0.984 | ✅ fewer mistakes on every shuffle (−5.7) |

**The challenge set shows weaknesses the old stress test hid.** P3 drops from 0.994 to 0.886 on it. Accuracy by defect type:
- Off-centre signs: **63%**
- Heavy JPEG: **77%**
- Blob occluders: 84%
- Two defects combined: 90%
- Glare: 95%
- Everything else: 96–98%

Realistic training defects fixed mostly what they imitate: blob occluders 84 → 89%, glare 95 → 97%. Off-centre framing and JPEG did not improve; neither appears in any training recipe.

**Re-check on new shuffles 3–5** (rule 3) and the two ideas together (`confirm4b`, `confirm4c`). Testing them together was added after seeing the shuffle 0–2 results; it was not in the frozen plan.

| Config | Mistakes, shuffles 0–2 | Mistakes, shuffles 3–5 | Challenge F1, 0–2 / 3–5 | Old stress F1 |
| --- | --- | --- | --- | --- |
| P3 | 43 / 41 / 44 | 47 / 42 / 42 | 0.886 / 0.885 | 0.983 |
| 1 Realistic defects | 44 / 41 / 41 | 52 / 41 / 38 | 0.892 / 0.893 | 0.983 |
| 3 Combined scores | 37 / 38 / 36 | 41 / 38 / 38 | 0.888 / 0.888 | 0.984 |
| **1 + 3 together** | **37 / 35 / 33** | **41 / 40 / 39** | **0.894 / 0.895** | 0.983 |

- Ideas 1 and 3 each passed all three pre-declared rules.
- Together they beat P3 on all 6 shuffles, both on clean images and on the challenge set, with the old stress score unchanged (−0.0003). ✅ **Adopted as the new final pipeline.**
- How it was moved into `pipeline/`:
  - The defect recipe is moved unchanged; checked identical on 1,392 images with the same random seed.
  - The combiner is fitted with 5-fold grouped CV in `train.py`. The research version used 3-fold CV inside each training fold.
  - The final model's random draws differ from the research runs, because it trains on a different set of images. Its own fold and test scores are in section 5.2.
- Idea 2 (crop averaging) failed and was not re-checked.
- Still unsolved: off-centre signs (64%) and heavy JPEG (77%). These are the clearest next steps, e.g. shift and compression copies in training, judged on the same challenge set.
