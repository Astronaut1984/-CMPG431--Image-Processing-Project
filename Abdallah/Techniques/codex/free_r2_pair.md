ROUND 2 critique, JUDGE 2 (Speed 20 vs 30). Your round-1 answer: Techniques/codex/free_r1_pair_answer.md (followed as written; probes replaced
grid settings as you asked). Code for facts: Techniques/free.py, fsets.py, stack.py, free_jobs.py (r2_pair, r2_pair_confirm), exploration/opinions.py.

Round-2 screen on the 5 tuning folds (2,010 true 20/30 photos, 6 Speed-20 sign-folds), best per family now:
SVM 18 [15/3] lefthog+anchor P64 C1 gmult1 A | QDA 18 [15/3] lefthog+anchor P32 reg0.5 orig B (and D same) | MLP 19 [12/7] D SP32 h32 alpha3 A
| logistic 22 [9/13] D SP64 C10 A | HGB 22 | MDA 25 | CatBoost 27 | ET 29 | Q+lbpleft probes: HGB 30, ET 32 | dsift+struct SVM 39.
Policy B (no Speed-20 jitter) hurt SVM (27 vs 20), MLP (32 vs 20) and HGB (43 vs 22); post-PCA standardisation hurt QDA (26 vs 18).

CONFIRMATION on all 25 folds (5 splits x 5 folds; ~9,700 true 20/30 photos), mistakes [20->30 / 30->20 only for votes]:
- 65 [51/14] svm lefthog+anchor std > pca:64 policy A {'C': 1, 'gmult': 1}
- 68 [49/19] qda lefthog+anchor std > pca:32 policy B {'reg': 0.5, 'priors': 'orig'}
- 72 [60/12] svm D std > pca:192 policy A {'C': 10, 'gmult': 2, 'class_weight': 'balanced'}
- 74 [48/26] mlp D std > pca:32 > std policy A {'hidden': [32], 'alpha': 3}
- 76 [51/25] svm D std > pca:64 policy A {'C': 1, 'gmult': 1}
- 79 [56/23] qda D std > pca:32 policy B {'reg': 0.5, 'priors': 'orig'}
- 80 [59/21] qda D std > pca:32 policy B {'reg': 0.9, 'priors': 'equal'}
- 83 [43/40] mlp D std > pca:32 > std policy A {'hidden': [64], 'alpha': 1}
- 86 [44/42] mlp D std > pca:32 > std policy A {'hidden': [32], 'alpha': 1}
- 97 [45/52] logreg D std > pca:64 > std policy A {'C': 0.3}
- 98 [60/38] hgb D raw policy A {'leaves': 15, 'l2': 1, 'iters': 300}
- 99 [62/37] hgb D raw policy A {'leaves': 15, 'l2': 10, 'iters': 300}
- 106 [40/66] logreg D std > pca:64 > std policy A {'C': 10}
- 109 [42/67] logreg D std > pca:64 > std policy A {'C': 3}
- 122 [74/48] svm digit std > pca:192 policy A {'C': 10, 'gmult': 1, 'class_weight': 'balanced'}
(25-fold total: 9750 photo-scorings (2430 distinct photos), 780 Speed-20 scorings from 26 Speed-20 sign-folds)

Votes on all 25 folds (members' weights / calibration fitted only on grouped 3-fold inner out-of-fold scores of each outer training part):
vote svmLA+qdaLA+mlp mean: errors 50, 20->30 45, 30->20 5
vote svmLA+qdaLA+mlp stack: errors 55, 20->30 47, 30->20 8
vote svmLA+qdaLA+mlp+svmF+qdaD mean: errors 55, 20->30 47, 30->20 8
vote svmLA+qdaLA+mlp+svmF+qdaD stack: errors 55, 20->30 46, 30->20 9
vote qdaLA+mlp stack: errors 56, 20->30 48, 30->20 8
vote svmLA+qdaLA+svmF mean: errors 56, 20->30 49, 30->20 7
vote qdaLA+mlp mean: errors 57, 20->30 47, 30->20 10
vote svmLA+qdaLA+svmF stack: errors 58, 20->30 49, 30->20 9
vote svmLA+qdaLA mean: errors 59, 20->30 47, 30->20 12
vote svmLA+qdaLA stack: errors 60, 20->30 50, 30->20 10
vote svmLA+svmF mean: errors 64, 20->30 53, 30->20 11
vote svmLA+mlp mean: errors 66, 20->30 56, 30->20 10
vote qda+logreg stack: errors 69, 20->30 54, 30->20 15
vote qda+logreg mean: errors 70, 20->30 54, 30->20 16
vote svmLA+svmF stack: errors 70, 20->30 63, 30->20 7
vote svmLA+mlp stack: errors 72, 20->30 65, 30->20 7
(svmLA = SVM lefthog+anchor P64 C1 gmult1 A; qdaLA = QDA lefthog+anchor P32 reg0.5 orig B; mlp = D SP32 h32 alpha3 A;
svmF = D P192 C10 gmult2 balanced A = the current winner's specialist; qdaD = QDA D P32 reg0.5 orig B.)

In the real pipeline judge 2 is a logistic combiner over [judge 1's own 20-vs-30 score, specialist score(s), digit-template score],
fitted on inner OOF scores; that run is queued (judge 1 = shipped RBF SVM). The current winner F's full pipeline makes ~11 Speed 20<->30
swaps per split (~55 over 25 folds) with ONLY svmF + templates + judge 1, so 50 for judge 2 alone is not yet a pipeline gain.

YOUR TASK (<= 60 lines, concrete):
1. The 5-fold screen ranked families badly vs 25 folds (QDA-D 18 -> 79, svmLA 18 -> 65). Pair fits are cheap (QDA 9 s, SVM 26 s,
   MLP 60 s per 25-fold run). Should round 3 tune judge 2 directly on all 25 folds? What selection-bias guard do you want
   (e.g., hold one split out of tuning, or rank by median of splits)? Be specific.
2. Round-3 grid (<= 8 each) for SVM, QDA, MLP around the lefthog+anchor (1,980) result, and feature variants around it
   (anchor alone 1,548; lefthog+anchor+ink 2,172; +struct; different PCA sizes). Say which families to stop.
3. Vote design for the pipeline: which members, mean vs stack, how many, and whether judge 1's score and templates should be
   members of the same average or inputs of a logistic combiner on top.
4. Anything in the code that would make these comparisons unfair (read free.py / stack.py), e.g. calibration in "mean" uses a
   per-member logistic fit with C=1 on standardised scores.
