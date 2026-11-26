You are a working partner on a university classical image-processing project (no deep CNNs). Task: 5-class traffic-sign classification
(0 Speed 20, 1 Speed 30, 2 No heavy trucks, 3 Priority, 4 Go straight), 6,960 GTSRB crops of 232 physical signs (tracks). Speed 20 has only 7 signs.
Read (read-only): Docs/agents.md (sections 3, 4 and 7 = log of ~280 variations already tried), pipeline/features.py, pipeline/images.py,
pipeline/augment.py, pipeline/classifier.py, train.py, exploration/README.md, exploration/CHOICE.md, exploration/opinions.py.
Shipped pipeline: 15% crop, 48px, equalised gray signed HOG + redness HOG + LBP, PCA192, RBF SVM C=10; stage-2 digit specialist
for 20 vs 30 at 64px with logistic combiner; copies: Speed20 jitter x10, 1 defect copy each, 12%/18% crop copies. ~35 fold mistakes per split.
The exploration found ring alignment + digit anchor + digit templates helped the 20/30 step a lot (22.5 vs 36.4 mistakes).

We will now run a broad, *properly tuned* search on 5 splits (grouped 5-fold CV, fold scores only).
Screens: (S) stage-1 5-class on originals only, scored as total errors and "errors outside the 20/30 pair";
(P) the 20-vs-30 specialist on true 20/30 photos; then full two-stage confirmation for finalists.
Each fit ~3 s on ~4.5k rows x PCA dims; machine has ~2 GB free RAM, 8 threads; lightgbm/xgboost/torch NOT installed; catboost, skimage are.

Please write, in your output file, a concise prioritised plan (max ~60 lines):
1. The ~15 most promising technique families NOT already exhausted in section 7, each with a concrete tuning grid (values), and which screen.
2. Which previously-rejected ideas were rejected only because of a shared default recipe and deserve a properly tuned retry (e.g. RF without PCA, kNN on LDA, logistic with tuned C, Gabor tuned).
3. Combination strategies (stacking/score-level fusion) that are cheap and principled given out-of-fold scores.
4. Pitfalls in this protocol (multiple comparisons, leakage) and how to keep the final pick honest.
Be specific and short. Do not write code files.
