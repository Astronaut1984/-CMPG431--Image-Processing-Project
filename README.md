# Traffic-sign recognition (CMPG431 Image Processing)

Classical image processing + classical machine learning (one small neural network with a single hidden layer of 32
units, inside the 2-3 layers the TA allows). It recognises 7 signs:
0 Speed 20 · 1 Speed 30 · 2 No heavy trucks · 3 Priority at intersection · 4 Go straight ·
5 Stop · 6 Uneven Road (5 and 6 added in the Phase 2 extension, 12 Dec 2026).

**Phase 2 in short:** the same pipeline, retrained with the 1,170 Phase 2 photos (780 Stop, 390 Uneven Road). Code
changes: the label list (`config.py`), loading several labelled folders (`data.py`, `train.py --extra-data`,
`train_external.py --more`), and the judge reading stage 1's 20-vs-30 score from the last column instead of column 5
(`m2.py`), plus memory savings. The full table of changes and the checks on the old classes are at the top of
`pipeline_explained.ipynb`.

## Run it (what the autograder does)

```
pip install -r requirements.txt
python predict.py --input-dir <folder of .png images> --output-csv predictions.csv
```

- Python 3.13, CPU only, no network needed. Only files ending in `.png` are read; everything else is ignored.
- Output: `file_name,class`, one row per `.png`.
- About 5 ms per photo after loading (2,250 photos in about 11 s on a laptop CPU; loading the model takes under 1 s).

**Quick self-test:** `python check_submission.py` runs `predict.py` on `samples/` (25 outside-test photos + one non-image
file), checks the CSV against the brief's rules, runs it twice to confirm the same answers, and scores it against
`samples/expected.csv`.

## What is in the repository

| Path | What it is |
|---|---|
| `predict.py` | Entry point. Loads `model.joblib`, writes the CSV. |
| `model.joblib` | The trained model M2 (about 13 MB). It was trained on all 6,960 training photos, the 2,250 clean external photos (`outside_tests/clean`), the 1,170 Phase 2 photos (classes 5 and 6) and 430 clean external Phase 2 photos (270 Stop and 120 Uneven Road from the official GTSRB test set, plus 40 hand-picked two-bump Uneven Road photos from the DFG dataset, white and yellow), 10,810 photos in all, built by `train_external.py`. |
| `pipeline/` | The pipeline as modules. `config` holds the shared settings. `images` handles reading, cropping and the redness map. `features` holds the stage-1 and digit features. `m2` holds the model: stage 1, the four digit readers and the judge. `classifier` holds the digit templates (and the previous pipeline F). `augment` and `ta_damage` (+ `ta_damage_pool.json.gz`, the TA's measured damage) make training copies. `data` and `training` load and prepare the training set. |
| `train_external.py` | Builds the shipped `model.joblib`: the same M2 recipe on the training set plus the clean external photos. |
| `train.py` | Training. `--all` makes the model from the training set alone. Without it, it runs an evaluation: 20% of signs are held out and the rest are split into 5 folds. |
| `pipeline_explained.ipynb` | The whole pipeline in one notebook, step by step, with the reason behind each choice and a picture of each step. |
| `results/train_holdout_cv.json` | The stored evaluation run (seed 42): every fold and test score and every prediction. |
| `check_submission.py`, `samples/` | The self-test above. |
| `data/` (not in git) | The image data. Download it from the Drive folder below. |

## Data (not in git)

The team's Drive folder `images`: https://drive.google.com/drive/folders/1EwUIqaFRrGDa415ywG5klnJbd9ywT7Gg?usp=sharing

It holds:
- `training_set/`: the 6,960 labelled photos the TA gave us. Folder = class; the file name is `sign_track_frame.png`.
- `gtsrb_original_train/`: the original GTSRB photos of our 5 classes, before the TA's damage.
- `outside_tests/`: 2,250 official GTSRB test photos of the 5 classes, from 75 signs we never trained on. For the shipped model, `outside_tests/clean` also holds folders `5/` and `6/`: 430 clean photos of Stop and Uneven Road (390 official GTSRB test photos + 40 hand-picked DFG photos, CC BY-NC-SA 4.0, Tabernik & Skocaj 2019) (https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html).
  - `clean/`: the photos untouched.
  - `damaged/`: one teacher-style damage per photo (a dark shape, glare or rain).
  - `by_kind/`: each damage kind at medium, high and extreme strength.
  - `corner/`: the sign moved off-centre.
  - `sheets/`: a picture of each variant.

**Where to put it on this branch (`main`):** download the Drive folder `images` (Drive's "Download all"
gives a zip), unzip it at the repository root and **rename `images` to `data`**:

```
<repo root>/
  data/                                  <- the Drive folder "images", renamed (git ignores it)
    training_set/0 ... 4/*.png             e.g. data/training_set/0/00000_00000_00000.png
    phase2_set/5, 6/*.png                  the Phase 2 photos (Stop, Uneven Road), e.g. 00014_00000_00000.png
    gtsrb_original_train/
    outside_tests/
  predict.py
  ...
```

`predict.py` does not need `data/`; only training, the notebook and your own tests do. Then:

```
python train_external.py --data data/training_set --extra data/outside_tests/clean --more data/phase2_set   # rebuild the shipped model.joblib: clean folder has classes 0-6 (about 4 min)
python train.py --data data/training_set --extra-data data/phase2_set --all     # training set + Phase 2 only (about 3 min)
python train.py --data data/training_set --extra-data data/phase2_set           # quick check of one split (about 7 min)
```

**The two commands are not the same thing:**

| | `--all` | without `--all` |
|---|---|---|
| What it is for | Builds a model from the training set only (the shipped one also adds the external photos, see `train_external.py`) | A quick sanity check of the recipe |
| Photos | All given photos (6,960 + 1,170 Phase 2 with `--extra-data`) train the model | 20% of the physical signs are held out as a test; the rest are split into 5 folds |
| Models trained | 1 | 6 (5 fold models + 1 model on all folds, scored on the held-out test) |
| Writes | `model.joblib` | `results/train_holdout_cv.json` (`model.joblib` is not touched) |

**The run without `--all` is not the project's real evaluation.** Its test and folds never change, because the random
seed is fixed (`--seed 42`). That makes it repeatable, but it scores the recipe on **one** particular split, and one
lucky or unlucky split can mislead. (Its test and folds keep every physical sign together and balance the classes.)

**The real testing is on the `archive` branch:** each pipeline scored on several splits (each a random test of whole
signs + 5 folds) and on outside tests built from the 2,250 GTSRB test photos of our 5 classes (signs it never trained
on). M2 was chosen among 11 pipelines in `Abdallah/final2.pdf` (code and raw results in `Abdallah/night_run/mix2/`).
The "Results" table below comes from the single seed-42 run plus the outside tests.

## How it works (short)

1. Cut 15% off each edge of the photo.
2. **Stage 1** looks at the whole sign at 48×48 pixels and picks one of the 5 signs: edge directions on the grey image
   (HOG), edge directions on a "how red" map, and surface texture (LBP), compressed to 192 numbers (PCA), into an RBF SVM.
3. If stage 1 says Speed 20 or 30, four **digit readers** each give an opinion, and a **judge** (logistic regression)
   weighs them together with stage 1's own 20-vs-30 score:
   - an RBF SVM on Ali and George's digit features (the left digit aligned on the "0": signed HOG, texture, outline)
   - a QDA on the left digit's HOG + the aligned digit
   - a small neural network (MLP, one hidden layer of 32) on all digit features
   - **digit templates:** the aligned left digit compared with one "2" or "3" per training sign, ignoring the 2 worst
     of 12 tiles so a sticker or glare over part of the digit does not decide.
   The judge is trained on the readers' opinions about signs they did not see, so it learns how far to trust each one.
4. Training copies of each photo:
   - the photo again with a 12% and an 18% border cut
   - signs other than Speed 20: one with a homemade defect (uneven light, glare, blur, noise, darkness, far away, rain)
   - every photo: one with extra **TA-style damage** (the TA's own polygons, glare and rain, measured from the training
     photos), because Phase 0 showed the hidden test is damaged more heavily than the training photos
   - Speed 20: 10 shifted copies and 2 more TA-style copies (only 7 real Speed 20 signs exist)

## Results

| Test | Accuracy | Weighted F1 |
|---|---|---|
| 5 folds (5,550 photos, signs never seen by their fold model) | 99.66% (19 mistakes) | 0.9966 |
| Held-out test (1,410 photos of 47 signs) | 99.93% (1 mistake) | 0.9993 |
| Outside test, clean (2,250 photos, shipped model) | 99.91% (2 mistakes) | 0.9991 |
| Outside test, damaged (2,250 photos, one TA-style damage each) | 99.33% (15 mistakes) | 0.9934 |
| Outside test, Phase-0-like damage (4,500 photos, heavier TA-style damage) | 98.13% (84 mistakes) | 0.9808 |

The previous model (pipeline F, submitted for Phase 0, where it scored 97.13% weighted F1) gave 26 / 2 / 3 / 16 / 123
mistakes on the same five tests. The last test is the one built to match Phase 0: F scores 97.10% there, close to its
real Phase 0 score; M2 scores 98.08%. On 2 fresh splits M2 also matched or beat F on the folds and locked tests
(`Abdallah/final2.pdf`).

**History:** every earlier experiment, the other team members' pipelines and the full comparison reports are on the
`archive` branch.
