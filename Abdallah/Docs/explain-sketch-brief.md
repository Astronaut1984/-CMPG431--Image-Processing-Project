# Brief for Codex: explain-sketch images of the Abdallah pipeline

Use the **explain-sketch** skill. Produce a **connected series of infographics** (one PNG each)
that explain two things to a non-programmer decision-maker:

- **A. How the Abdallah traffic-sign pipeline works and how it was trained and checked.**
- **B. How the other models (k-NN, logistic regression, forests, ...) were tested, shown as the
  SAME pipeline drawing with one seat swapped.**

The reader's stated confusions (make these the central questions):

1. "What does *6,960 images, 232 real signs* mean?"
2. "How exactly were the folds created?" (down to the smallest detail)
3. "What exact features does each model receive?"
4. "Where did the other models sit in the pipeline when they were tested? Were they tested on
   the folds? Why does the picture of their test not look like the pipeline picture?"

## Hard rules

- **Save every image into `Abdallah/Docs/img/explain/`** as `01-...png`, `02-...png`, ... Create
  that folder. **Change no existing file.** The image-generation tool MAY write its temporary
  outputs under the Codex home folder: that is allowed and expected. Copy each finished image
  into the destination folder, then delete the temporary copies you created under the Codex
  home, and report the total size written there. Do not ask questions: this is a non-interactive
  run, so decide and proceed, and list any assumption in the index file. Do not train models, do not run
  `train.py`, do not create caches or `__pycache__` (set `PYTHONDONTWRITEBYTECODE=1` if you run
  Python). Total new files must stay well under 50 MB.
- **Accuracy over beauty.** Every number on an image must come from this brief or from the files
  listed under "Sources". If you cannot verify something, write "not verified" on the image
  rather than inventing it. After generating, re-read every label and number and regenerate if
  any is wrong or illegible.
- **Plain language, large text.** No function names, no library names on the images, except the
  short labels HOG, LBP, PCA, SVM (each explained in a few words once).
- **Connected series.** Same colour meaning in every image (below), same icon for the same thing,
  a small "map strip" at the top of each image showing all steps with the current one
  highlighted, and a "next: ..." pointer at the bottom right.
- Colours: blue = input / whole-sign look, teal/green = digits look and specialist,
  orange = decision / referee, purple = training and folds, yellow = notes and warnings,
  red = held-out test (locked).
- Landscape, hand-sketched on subtle graph paper, as the skill describes.
- At the end, write a short index (`Abdallah/Docs/img/explain/README.md`) listing each image and
  its one-line takeaway, plus anything you marked "not verified".

## Sources (read-only)

- `Abdallah/train.py` — split, folds, referee fitting.
- `Abdallah/pipeline/` — `config.py`, `images.py`, `features.py`, `classifier.py`, `augment.py`, `training.py`.
- `Abdallah/research/sweep.py` (functions `make_model`, `Ctx`, `screen`, and the base settings)
  and `Abdallah/research/methods.py` (`make_classifier`) — how other models were tested.
- `Abdallah/Docs/README.md` sections 2, 3 and 7 — experiment log and scores.
- `Abdallah/research/results/train_holdout_cv.json` — exact split and fold membership
  (`split.training_tracks`, `split.test_tracks`, `split.*_class_counts`, `folds[].validation_tracks`,
  per-fold `accuracy`, `errors`). The file is large: read only those keys.
- A clean example sign for small illustrations: `Training_Set/0/00000_00004_00013.png`.

## Verified facts (already checked against the code)

### 1. The data
- 5 sign classes: 0 Speed 20, 1 Speed 30, 2 No heavy trucks, 3 Priority at intersection, 4 Go straight.
- A file name `00001_00012_00007.png` = class 1, **track 12**, frame 7.
- **A track = one real, physical sign filmed 30 times** as a car drives past. The 30 photos are
  near-duplicates (the sign gets bigger and sharper frame by frame).
- **232 real signs x 30 photos = 6,960 images.** This is the meaning of "6,960 images, 232 real signs".
- Per class (real signs / images): Speed 20: 7 / 210. Speed 30: 74 / 2,220. Trucks: 67 / 2,010.
  Priority: 44 / 1,320. Straight: 40 / 1,200.
- Why it matters: if photo 7 is in checking and photos 6 and 8 are in training, the model looks
  better than it is. So every split is made **by real sign, never by photo**.

### 2. The locked test set (current `train.py`)
- 20% of the real signs are picked at random, balanced per class, random seed 42, and locked away.
- Test: **47 signs, 1,410 images** (per class images: 30 / 450 / 420 / 270 / 240, i.e. 1 / 15 / 14 / 9 / 8 signs).
- Training part: **185 signs, 5,550 images** (per class images: 180 / 1,770 / 1,590 / 1,050 / 960,
  i.e. 6 / 59 / 53 / 35 / 32 signs).
- The test contains only **one** real Speed 20 sign.
- No copies are ever made of test images.

### 3. The five folds (on the 5,550 training images only)
- The 185 training signs are dealt into 5 groups, balanced per class, whole signs only, seed 42.
- Each fold: train on 4 groups (**4,440 images**), check on the 5th (**1,110 images**).
  Every image is checked exactly once.
- Inside a fold, **everything is learned again from scratch using only that fold's training signs**:
  the rescaling, the squeeze to 192 numbers, both judges and the referee.
- Copies of a sign always stay on the same side as the sign. Checking uses untouched originals only.
- Fold scores (accuracy / mistakes): 99.82% / 2, 99.73% / 3, 99.28% / 8, 99.37% / 7, 98.38% / 18.
  Average 99.32%. Fold 5 trains on only four real Speed 20 signs, which is why it is the worst.
- Then the final model is trained on all 5,550 and scored **once** on the locked test: 99.86% (2 mistakes).
- Get the exact per-fold sign lists and per-class counts from the JSON and show them.

### 4. Training copies (training side only)
- Every image is used 4 times: original, one damaged copy, a looser crop (12%), a tighter crop (18%).
- Each Speed 20 image also gets 10 "jitter" copies: rotation up to 8 degrees, zoom 0.92-1.08,
  shift up to 4%, brightness change, sometimes light blur.
- The damaged copy gets ONE random defect. Half the time a simple kind: soft glare, strip from
  an edge, blur (focus or motion), noise, darkness, uneven light. Otherwise a realistic kind:
  dark patch over the centre, thin dark bars, hard white glare, "far away" (shrunk to 14-24 px
  and enlarged), or far away plus glare / noise / uneven light. Position, size and strength are random.
- 5,550 images -> **24,000 training pictures** (5,550 x 4 + 180 x 10).

### 5. Exact features
Both looks start by cutting 15% off each edge.

**Look 1, whole sign, resized to 48 x 48 -> 4,544 numbers (used by Judge 1):**
- Grey copy with contrast stretched -> edge-direction counts (HOG): 8 px cells, 16 px blocks
  moving 8 px, 18 directions over the full 360 degrees -> **1,800**
- "How red" map (red minus the larger of green and blue, divided by total brightness, boosted x3;
  white = red) -> the same HOG -> **1,800**
- Texture (LBP) on the stretched grey copy: each pixel compared with 8 neighbours 2 px away,
  59 pattern types counted in each cell of a 4 x 4 grid -> **944**

**Look 2, digits, resized to 64 x 64, grey -> 4,260 numbers (used by Judge 2):**
- Digit band = rows 20-80%, columns 8-92% (39 x 53 px), contrast stretched.
- Left digit (the "2" or the "3") = the left 28 columns of the band, resized to 32 x 40 ->
  HOG, 8 px cells, 9 directions -> **432**
- Small picture of the band, 24 x 14 -> **336**
- Sign centre = rows and columns 20-80% (39 x 39 px), resized to 40 x 40 -> fine HOG,
  4 px cells, 9 directions -> **2,916**
- Small picture of the centre, 24 x 24 -> **576**

### 6. The decision (prediction)
- **Judge 1:** rescale -> squeeze 4,544 to 192 numbers (PCA) -> RBF SVM (C = 10, balanced class
  weights) -> one of the 5 signs.
- If Judge 1 says trucks, priority or straight: that is the final answer.
- If Judge 1 says 20 or 30: the **Referee** (a small logistic model) weighs two scores and decides:
  (a) Judge 1's own 20-versus-30 score, (b) **Judge 2**, the specialist: rescale -> squeeze 4,260
  to 192 -> RBF SVM trained only on Speed 20 and Speed 30 pictures.
- Both looks are computed for every image, but Judge 2 is consulted only for those images.
- Weakness to show: a speed sign that Judge 1 calls "trucks" never reaches the specialist.
- The referee is trained on scores from judges that never saw that sign (a second, inner 5-fold
  split by sign over the Speed 20 / 30 images).
- An unreadable file is answered as Speed 30.

### 7. How the other models were tested ("screening")
Show this as the **same pipeline drawing as section 6**, with:
- the **Judge 1 seat highlighted** and the candidate models queuing to sit in it one at a time,
- the **specialist and referee greyed out** (not used in this test),
- everything upstream (data, crop, Look 1 numbers, rescale, squeeze to 192) unchanged.

Facts:
- Data: **all 6,960 images, 232 signs** (this was before the locked test existed).
- Folds: 5 folds by real sign, balanced per class, **one shuffle only (seed 0)**.
- Training copies in this test: 10 jitter copies per Speed 20 image + 1 damaged copy per image
  (the six simple defect kinds only). No crop copies.
- Score: mistakes out of 6,960 on the checked signs, plus the same check after one fake defect.
- **One fixed setting per model, never tuned:** polynomial SVM degree 2; logistic regression C 0.1;
  k-NN 5 neighbours, closer ones count more; extra trees 500 trees; gradient boosting 300 rounds;
  random forest 500 trees; AdaBoost 200 rounds of depth-3 trees; LDA; QDA; ridge; naive Bayes;
  nearest centroid; one-vs-rest SVM.
- Only the RBF SVM had settings searched (C and gamma): no gain.
- Round 1 (earlier features, RBF SVM = 68 mistakes): polynomial SVM 73-75, logistic 135,
  gradient boosting 163, k-NN 191, extra trees 208. Confirm in `sweep.py` exactly which features
  round 1 used; if you cannot, label them "earlier whole-sign features (not verified)".
- Round 3 (final 4,544 features, RBF SVM = 62): LDA 57, one-vs-rest SVM 65, forest without the
  squeeze step 70, ridge 81, QDA 112, forest with the squeeze 177, AdaBoost 206,
  nearest centroid 299, naive Bayes 798.
- LDA made fewer mistakes in total but more of the kind the specialist cannot fix (20 against 13),
  so it was rejected.
- Unfairness to show: the forest went from 177 to 70 just by skipping the squeeze step, so one
  shared recipe does not suit every model.
- **Second test, Judge 2 seat:** the same idea with the specialist seat swapped, on Speed 20 / 30
  images only, 4,260 digit numbers (today's SVM = 32 mistakes): polynomial SVM 37, k-NN 50,
  AdaBoost 60, forest 61, LDA 69, logistic 107, naive Bayes 257.

## Suggested series (adjust if a clearer split exists)

1. **The data** — one real sign filmed 30 times; 232 signs x 30 = 6,960; the five classes with counts.
2. **Locking the test away** — 232 signs -> 185 training / 47 test, per class, by sign.
3. **Building the five folds** — the 185 signs dealt into 5 groups; who trains, who is checked,
   per fold, with per-class counts and the fold scores.
4. **Inside one fold** — copies made, what is learned from scratch, what is scored, the inner
   split that trains the referee.
5. **Look 1: the whole sign** — every step from pixels to 4,544 numbers, with real small pictures.
6. **Look 2: the digits** — every step from pixels to 4,260 numbers, with real small pictures.
7. **The decision** — Judge 1, the 20/30 question, Judge 2, Referee, final answer.
8. **Testing other models in the Judge 1 seat** — image 7 redrawn with the seat swapped and the
   unused parts greyed out, plus the result bars.
9. **Testing other models in the Judge 2 seat** — same, for the specialist.
10. **Side by side: today's check vs the older model test** — data used, folds, shuffles, copies,
    tuning, in two columns.
