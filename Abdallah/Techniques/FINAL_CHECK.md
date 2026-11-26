# Final check: submitted pipeline vs F (26 Nov 2026)

**Verdict: F is better, so F is what `main` now submits.** F won on all 6 fresh splits. On the outside test it made
16 mistakes on damaged photos instead of 19, and tied on clean ones.

- **Submitted** = the Comparison.pdf winner (shipped until 26 Nov).
- **F** = the same judge 1, plus a better Speed 20 vs 30 decision:
  - the specialist SVM also gets the left digit aligned on the "0", with gamma x2;
  - digit templates are a third opinion for the referee.
- **How it was run:** `py -3.13 -m Techniques.final_check 6 3` (from `Abdallah/`). The summary is made by `Techniques.final_check_partial`.
- **Splits:** 6 of the 18 active splits that the Techniques/FreeSearch searches never used, picked with seed 20261126 before any score was read (`results/final_check/CHOSEN.txt`):
  - new07_s0, new05_s0, ali_02, locked_s0, locked_s1, new10_s0
  - locked_s0 and locked_s1 have the same test signs as the searches' locked_s2, but different folds.
- **Training copies:** both pipelines use the same ones (train.py recipe). Per split there are 5 fold models + 1 test model.
- **Outside test:** each pipeline is trained once on all 6,960 photos and scored on 2,250 clean + 2,250 damaged GTSRB photos.

| | Submitted | F |
|---|---:|---:|
| Fold mistakes per split | 30 / 38 / 39 / 29 / 29 / 44 (mean **34.8**) | 22 / 29 / 23 / 19 / 20 / 27 (mean **23.3**) |
| Folds: accuracy / weighted F1 / macro F1 | 99.38% / 0.9938 / 0.9808 | 99.58% / 0.9958 / 0.9887 |
| Test mistakes per split | 10 / 5 / 3 / 8 / 8 / 6 (mean **6.67**) | 6 / 3 / 3 / 5 / 5 / 4 (mean **4.33**) |
| Tests: accuracy / weighted F1 / macro F1 | 99.52% / 0.9950 / 0.9864 | 99.68% / 0.9968 / 0.9911 |
| Outside clean, all-photo model: mistakes / accuracy / weighted F1 / macro F1 | 3 / 99.87% / 0.9987 / 0.9988 | 3 / 99.87% / 0.9987 / 0.9988 |
| Outside damaged, all-photo model: mistakes / accuracy / weighted F1 / macro F1 | 19 / 99.16% / 0.9913 / 0.9709 | **16 / 99.29% / 0.9928 / 0.9773** |
| Training on all photos (3 fits at once) | 124 s | 137 s |

**The port into `main` was checked.** F was moved into `main`'s `pipeline/` and `train.py`, and `train.py --all` was
run. The model it made gives exactly the same answers as this run's F model on all 4,500 outside photos. It trains in
2 min 24 s and is 11.9 MB.

**Checked from a fresh clone of `main`, with the exact grader command:**
- outside clean: 3 wrong; outside damaged: 16 wrong;
- about 36 s per 2,250 photos, model loading included;
- the self-test passes 25/25;
- a messy folder works, with junk files, broken and empty files, and odd names;
- two runs give the same answers.

The seed-42 evaluation run of `train.py` gave 26 fold mistakes (was 38) and 2 test mistakes (was 2).
