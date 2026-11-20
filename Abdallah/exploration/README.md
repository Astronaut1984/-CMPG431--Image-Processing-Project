# Exploration (Task 2): looking for a pipeline that beats today's on average

Everything here is research code. Nothing in `pipeline/`, `train.py`, `predict.py` or `model.joblib` was changed.

## How ideas are judged
- **Splits:** the 43 splits of `comparison/splits/all_splits.json` (Ali's 10, locked x 3 shuffles, 10 new tests x 3 shuffles). Every split is by physical sign; copies are drawn once with train.py's own recipe and seeds and follow their source sign.
- **The winner is chosen by fold scores only** (each split's 5 folds). `CHOICE.md` records the winner and at most 5 finalists, with the time, **before** any test or outside score is computed. Only then does `final_scores.py` score the finalists and the baseline on the 21 tests and the outside test, once.
- **Screening** (cheap, to find candidates): `pair_screen.py` (Speed 20 vs 30 ideas, set P10 = 10 splits) and `s1_screen.py` (5-class ideas, set S4 = 4 splits).
- **Confirmation** (all 43 splits): stage-1 answers from `s1_screen.py --set ALL --crops 0.12,0.18` and referee opinions from `pair_screen.py --set ALL --full`, assembled into full two-stage fold answers by `full_eval.py`.

## What differs from train.py in these runs (measured, not hidden)
- Scaler + PCA are computed in chunks with an exact/subspace-iteration eigensolver (`common.LeanPCA`) instead of sklearn's randomized PCA, to fit in memory.
- The 20/30 referee for fold f is fitted on the other 4 folds' out-of-fold scores ("cross-fitted") instead of train.py's inner 5-fold fit; for a test model it is fitted on the split's 5-fold out-of-fold scores.
- The in-run baseline uses exactly this recipe too, so every comparison is like for like; its agreement with the official baseline run (`comparison/results/abdallah_runs.json`) is reported.

## Files
| File | What it does |
|---|---|
| `common.py` | data, splits, copies, memory-light scaler+PCA+SVM, memory guard |
| `opinions.py` | Speed 20 vs 30 "opinions" (feature + model, one score per photo) |
| `pair_screen.py` | fits opinions per fold, caches scores, evaluates any combination |
| `s1_screen.py` | 5-class screen and the stage-1 part of confirmations |
| `full_eval.py` | full pipeline fold answers from cached pieces |
| `grouping.py` | test-time grouping of photos of the same sign (add-on idea) |
| `final_scores.py` | tests + outside test, after CHOICE.md |
| `codex/` | Codex's brief and report; `codex_s1.py` / `codex_opinions.py` are its variants |
| `cache/` | per-split answers and scores (small files, no feature caches) |
| `results/` | tables (markdown + json) |
