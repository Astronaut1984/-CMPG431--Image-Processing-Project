# Traffic-sign recognition (CMPG431 Image Processing)

Classical image processing + classical machine learning (no neural networks). It recognises 5 signs:
0 Speed 20 · 1 Speed 30 · 2 No heavy trucks · 3 Priority at intersection · 4 Go straight.

## Run it (what the autograder does)

```
pip install -r requirements.txt
python predict.py --input-dir <folder of .png images> --output-csv predictions.csv
```

- Python 3.13, CPU only, no network needed. Only files ending in `.png` are read; everything else is ignored.
- Output: `file_name,class`, one row per `.png`.
- About 16 ms per photo, model loading included (2,250 photos in about 36 s on a laptop CPU).

**Quick self-test:** `python check_submission.py` runs `predict.py` on `samples/` (25 outside-test photos + one non-image
file), checks the CSV against the brief's rules, runs it twice to confirm the same answers, and scores it against
`samples/expected.csv`.

## What is in the repository

| Path | What it is |
|---|---|
| `predict.py` | Entry point. Loads `model.joblib`, writes the CSV. |
| `model.joblib` | The trained model (about 12 MB). It was trained on all 6,960 training photos. |
| `pipeline/` | The pipeline as modules. `config` holds every setting. `images` handles reading, cropping and the redness map. `features` holds the two "looks" at a sign. `classifier` holds Judge 1, the Speed 20/30 specialist, the digit templates and the referee. `augment` makes training copies. `data` and `training` load and prepare the training set. |
| `train.py` | Training. `--all` makes the shipped model. Without it, it runs an evaluation: 20% of signs are held out and the rest are split into 5 folds. |
| `pipeline_explained.ipynb` | The whole pipeline in one notebook, step by step, with the reason behind each choice and a picture of each step. **Not yet updated:** it still shows the version before the aligned digit and the digit templates (26 Nov). |
| `results/train_holdout_cv.json` | The stored evaluation run (seed 42): every fold and test score and every prediction. |
| `check_submission.py`, `samples/` | The self-test above. |
| `data/` (not in git) | The image data. Download it from the Drive folder below. |

## Data (not in git)

The team's Drive folder `images`: https://drive.google.com/drive/folders/1EwUIqaFRrGDa415ywG5klnJbd9ywT7Gg?usp=sharing

It holds:
- `training_set/`: the 6,960 labelled photos the TA gave us. Folder = class; the file name is `sign_track_frame.png`.
- `gtsrb_original_train/`: the original GTSRB photos of our 5 classes, before the TA's damage.
- `outside_tests/`: 2,250 official GTSRB test photos of the 5 classes, from 75 signs we never trained on.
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
    gtsrb_original_train/
    outside_tests/
  predict.py
  ...
```

`predict.py` does not need `data/`; only training, the notebook and your own tests do. Then:

```
python train.py --data data/training_set --all     # rebuild model.joblib (about 2.5 min on a laptop CPU)
python train.py --data data/training_set           # quick check of one split (about 6 min)
```

**The two commands are not the same thing:**

| | `--all` | without `--all` |
|---|---|---|
| What it is for | Builds the model that is submitted | A quick sanity check of the recipe |
| Photos | All 6,960 train the model | 20% of the physical signs are held out as a test; the rest are split into 5 folds |
| Models trained | 1 | 6 (5 fold models + 1 model on all folds, scored on the held-out test) |
| Writes | `model.joblib` | `results/train_holdout_cv.json` (`model.joblib` is not touched) |

**The run without `--all` is not the project's real evaluation.** Its test and folds never change, because the random
seed is fixed (`--seed 42`). That makes it repeatable, but it scores the recipe on **one** particular split, and one
lucky or unlucky split can mislead. (Its test and folds keep every physical sign together and balance the classes.)

**The real testing is on the `archive` branch:** the pipeline scored on many different splits (each a random test of
whole signs + 5 folds) and on an outside test of 4,500 GTSRB photos from signs it never trained on. The earlier version
(without the aligned digit and the templates) is in `Abdallah/Comparison.pdf` (23 splits); this version against it is
in `Abdallah/Techniques/Techniques.pdf` (5 splits) and `Abdallah/Techniques/FINAL_CHECK.md` (6 other splits).
The "Results" table below comes from the single seed-42 run plus the outside test.

## How it works (short)

1. Cut 15% off each edge of the photo.
2. **Judge 1** looks at the whole sign at 48×48 pixels and picks one of the 5 signs. It uses three measurements:
   - edge directions on the grey image (HOG)
   - edge directions on a "how red" map
   - surface texture (LBP)

   These are compressed to 192 numbers (PCA) and passed to an RBF SVM.
3. If Judge 1 says Speed 20 or 30, the photo is zoomed to 64×64 and a **referee** (logistic regression) weighs
   three opinions to decide 20 or 30:
   - Judge 1's own 20-vs-30 score
   - a **specialist** SVM that reads the digits. It also gets the left digit **aligned on the "0"**: the "0" is found
     first (template match on the ink), and the left digit is cut out at a fixed place from it, so an off-centre
     sign still gives a well-placed "2" or "3".
   - **digit templates:** the aligned left digit is compared with one "2" or "3" template per training sign,
     ignoring the 2 worst of 12 tiles so a sticker or glare over part of the digit does not decide.
4. Training adds the following copies of each photo:
   - one with a random defect (glare, blur, occluder, darkness, ...)
   - 10 jittered copies of each Speed 20 photo (only 7 real Speed 20 signs exist)
   - the photo again with a 12% and an 18% border cut

## Results

| Test | Accuracy | Weighted F1 |
|---|---|---|
| 5 folds (5,550 photos, signs never seen by their fold model) | 99.53% (26 mistakes) | 0.9952 |
| Held-out test (1,410 photos of 47 signs) | 99.86% (2 mistakes) | 0.9986 |
| Outside test, clean (2,250 photos, shipped model) | 99.87% (3 mistakes) | 0.9987 |
| Outside test, damaged (2,250 photos, shipped model) | 99.29% (16 mistakes) | 0.9928 |

The team compared the earlier version of this pipeline (without the aligned digit and the templates) with a CatBoost
pipeline on 23 different splits. It made 35.5 vs 96.2 mistakes per split, 7.2 vs 18.4 per test, and 21.9 vs 76.1 on
damaged outside photos. On clean outside photos the two tied. Adding the aligned digit and the templates then cut the
mistakes again on 6 fresh splits: 34.8 to 23.3 per split, 6.7 to 4.3 per test, and 19 to 16 on damaged outside
photos (clean: 3 for both).

**History:** every earlier experiment, the other team members' pipelines and the full comparison reports are on the
`archive` branch.
