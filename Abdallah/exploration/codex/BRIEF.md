# Brief for Codex: explore redesigns of a classical traffic-sign classifier

You are a partner in an exploration. Work autonomously, write code and run it, and finish with a
short report. Read this whole brief first.

## The problem
- Course project (classical computer vision). Classify 5 GTSRB traffic signs: 0 Speed 20,
  1 Speed 30, 2 No heavy trucks, 3 Priority at intersection, 4 Go straight.
- Training photos: `Abdallah/images/training_set/<class>/<sign>_<track>_<frame>.png`, 6,960 photos,
  232 physical signs ("tracks"), 30 near-identical frames each. Speed 20 has only 7 signs.
  Sizes 25-216 px, the sign fills the photo except a ~10% margin. The photos already carry
  drawn-in damage (dark polygons, glare discs, rain streaks, dark/washed frames, blur).
- Grading: weighted F1 on a hidden test (probably GTSRB test photos with similar damage).
- Today's pipeline (`Abdallah/pipeline/`, `Abdallah/train.py`, `Abdallah/Docs/agents.md` sections
  3, 4 and 7 = ~205 variants already tried, read section 7 before proposing anything):
  crop 15% of each edge -> 48x48 -> signed HOG of the equalised gray image + signed HOG of a
  "redness" map + LBP (4,544 numbers) -> scaler -> PCA 192 -> RBF SVM (C=10). A Speed 20 vs 30
  specialist (digit HOG + thumbnails at 64 px) and a logistic "referee" combine with stage 1's
  own 20-vs-30 score. Training rows: originals + 10 jittered copies of each Speed 20 photo + one
  damaged copy of every photo + 12%/18% crop copies. About 99.4-99.5% accuracy on grouped folds,
  ~2 ms per photo, 9.6 MB model. ~75% of the remaining mistakes are Speed 20 <-> 30 on tiny or
  occluded photos.

## Your strand: fundamentally different designs (the user: "our current pipeline could be thrown to trash and another one made... EXPLORE AS MUCH AS YOU CAN")
Explore designs that differ from today's in a real way, and measure them. Ideas (pick freely,
add your own; aim for at least 12 measured variants, each a real idea, not a knob sweep):
- Locating / normalisation: ring- or moment-based centring and scaling, affine normalisation from
  the red ring or the sign's outline, multi-hypothesis crops, deskewing.
- Features: HOG pyramids (PHOG), colour HOG (max gradient over channels), opponent / chroma
  channels, CoHOG (co-occurrence HOG), LTP / LPQ, dense SIFT + Fisher vectors or VLAD with a
  spatial grid, Zernike moments, integral channel features, colour names.
- Classifiers: histogram-intersection or chi-square kernels via explicit maps
  (sklearn AdditiveChi2Sampler, Nystroem), LDA-whitening + RBF, one-vs-rest SVMs, ECOC,
  random forests / extra trees without PCA, HistGradientBoosting on PCA scores, NCA + kNN,
  stacking of per-block SVMs, a fixed (pre-declared) ensemble of different models.
- Whole redesigns: a single one-stage model on all features, a hierarchical design (shape/colour
  family first, then the sign), a different 20-vs-30 strategy if you see one.
- **No neural networks of any kind** (course rule; not even a small MLP or an "extreme learning
  machine"). Classical image processing and classical ML only. No pretrained models.

## The harness (already written, use it)
- `exploration/common.py`: data (`photos()`, `copies()`), splits, `rows()` (feature rows in memory,
  float16), `LeanPCA`, `LeanSVM` (memory-light scaler + PCA + RBF SVM), `free_commit_gb()`,
  `wait_for_memory()`.
- `exploration/s1_screen.py`: 5-class screen. Put your variants in a NEW file
  `exploration/codex_s1.py` as a dict `S1VARIANTS` with the same entries as `s1_screen.variant()`
  makes (feature / fit / predict; see the docstring). Run from `Abdallah/`:
  `python -m exploration.s1_screen --set S4 --variants base,<yours>` then
  `--report base,<yours> --out codex_s1_screen.md`. It caches one tiny file per split, so a
  variant is never recomputed. 'approx. full' needs the digit opinion cache, which my own run is
  producing for the P10 splits (S4 is a subset of P10); if missing, just report errors and
  "outside the pair".
- `exploration/pair_screen.py` + `exploration/opinions.py`: the Speed 20 vs 30 screen (I own this
  strand). If you have a 20/30 idea, add it as an opinion in a NEW file
  `exploration/codex_opinions.py` (dict `OPINIONS`, same format) and evaluate it with
  `--eval "s1pair+digit" "s1pair+digit+<yours>"`.
- Screening set S4 = 4 splits x 5 folds; the comparison unit is the split: report mistakes per
  split, the total, and how many splits each variant wins vs `base`. Gains under ~7 mistakes per
  6,960 photos were treated as ties in earlier rounds. If something looks clearly good, also run
  it on more splits (`--splits` with ids from `comparison/splits/all_splits.json`, e.g. new06_s0,
  new07_s0, new08_s0, new09_s0, new10_s0, ali_05..ali_10, locked_s1).

## Hard rules
1. **Where you may write:** only inside `Abdallah/exploration/codex/`, plus the two new files
   `exploration/codex_s1.py` and `exploration/codex_opinions.py`, plus result caches the harness
   writes under `exploration/cache/` and tables under `exploration/results/` whose names start
   with `codex_`. Do not edit any other file (not `common.py`, `s1_screen.py`, `pair_screen.py`,
   `opinions.py`). Never touch `Abdallah/pipeline/`, `research/`, `comparison/`, `train.py`,
   `predict.py`, `model*.joblib`, `ali/`, `George/` or the repo root. **Do not commit.**
2. **Never look at test photos.** Do not read `Abdallah/images/outside_tests/`, and do not score
   any split's `test_tracks` (the harness only scores folds; keep it that way).
3. **Disk is nearly full:** do not write feature caches or models to disk. Everything you add in
   total must stay under 150 MB (result caches are a few KB each). Set `PYTHONDONTWRITEBYTECODE=1`.
4. **Memory is short** (16 GB, but other jobs use most of it; often < 1.5 GB of commit free).
   One heavy run at a time. Before each run check
   `python -c "from exploration.common import free_commit_gb; print(free_commit_gb())"` (first
   number = free commit GB). Start a run only if it is >= 2.0; otherwise develop and test on tiny
   subsets (<= 600 photos) and check again later (another job ends around 19:30 local time).
   Keep a run's peak under ~900 MB: `--jobs 2` at most, `OPENBLAS_NUM_THREADS=4`, no float64
   copies of big matrices, no precomputed kernels bigger than ~5,000 x 5,000.
5. Python: use `C:\Users\LOQ\AppData\Local\Programs\Python\Python313\python.exe` (the `py`
   launcher does not work in your sandbox). numpy, opencv, scikit-learn, scipy, scikit-image,
   joblib, pandas are installed. Nothing may be installed or downloaded.
6. Report honestly: every number in your report must come from the cache / result files the
   harness wrote. Say what failed, what you did not finish, and any bug you found in my harness
   (do not fix it yourself; describe it).

## Deliverable
`Abdallah/exploration/codex/REPORT.md` (short, bullets):
- every variant: what it is in one line, mistakes per split on S4, total, outside the pair,
  approx. full, splits won / lost vs base; per-photo time and model size estimate for the leaders;
- the 1-3 designs you recommend for a full confirmation on all 43 splits, and why;
- which ideas failed and the likely reason.
Your final message: the same table and recommendation, briefly.
