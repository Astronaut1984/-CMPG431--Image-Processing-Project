You are the critic in ROUND 1 of the free model search (classical ML) for JUDGE 2 = Speed 20 vs Speed 30 re-decision.
Your own round-0 design is in Techniques/codex/free_r0_answer.md; it was run as written except these run-time deviations:
DEV1 trees/boosting on the 4,544-number 5-class set use originals only (judge 1 only, not this judge).
DEV2 rf/et max_features 0.2 (not 0.5) on D (5,808 numbers): 0.5 would take ~15 min per fit.
DEV4 two reference rows: F's specialist (D, P192, C10, gamma x2, balanced) and the shipped specialist (digit 4,260, P192, C10, balanced).
Code you may read for facts: Techniques/free.py (Prep, make, run, oof), Techniques/fsets.py, Techniques/stack.py, exploration/opinions.py.
Do not treat older project notes as truth.

Scoring: 5 tuning folds (fold 1 of each of 5 splits), true Speed 20/30 photos only: 2,010 photos, of which only 180 are Speed 20,
coming from just 6 Speed-20 sign-folds (2,1,1,1,1 signs). So 20->30 mistakes come from very few physical signs: noisy.
Each line: total mistakes [20->30 / 30->20], features | preparation | training policy | parameters.
Policies: A = originals + Speed20 jitter x10 + one defect copy + 12%/18% crop copies; B = A without the Speed20 jitter; O = originals.


## cat
- 27 [23/4] D | raw | policy A | depth=3, l2=15 (32s/fit)
- 27 [19/8] Q | raw | policy A | depth=3, l2=15 (16s/fit)
- 28 [24/4] Q | raw | policy A | depth=7, l2=15 (50s/fit)
- 29 [19/10] D | raw | policy A | depth=7, l2=15 (214s/fit)
- 30 [22/8] Q | raw | policy A | depth=7, l2=3 (47s/fit)
- 30 [22/8] D | raw | policy A | depth=5, l2=15 (76s/fit)
- 33 [27/6] Q | raw | policy A | depth=5, l2=3 (23s/fit)
- 34 [23/11] Q | raw | policy A | depth=5, l2=15 (28s/fit)
- 35 [28/7] D | raw | policy A | depth=5, l2=3 (71s/fit)
- 35 [27/8] D | raw | policy A | depth=3, l2=3 (30s/fit)
- 35 [28/7] D | raw | policy A | depth=7, l2=3 (197s/fit)
- 37 [24/13] Q | raw | policy A | depth=3, l2=3 (16s/fit)

## et
- 29 [29/0] Q | raw | policy A | n=400, max_features=sqrt, leaf=3, bootstrap=False (2s/fit)
- 31 [30/1] Q | raw | policy A | n=400, max_features=sqrt, leaf=1, bootstrap=False (1s/fit)
- 31 [26/5] Q | raw | policy A | n=400, max_features=0.5, leaf=8, bootstrap=False (19s/fit)
- 31 [28/3] D | raw | policy A | n=400, max_features=0.2, leaf=1, bootstrap=False (172s/fit)
- 32 [25/7] Q | raw | policy A | n=400, max_features=0.5, leaf=1, bootstrap=False (24s/fit)
- 34 [31/3] D | raw | policy A | n=400, max_features=0.2, leaf=3, bootstrap=False (143s/fit)
- 34 [33/1] D | raw | policy A | n=400, max_features=sqrt, leaf=1, bootstrap=False (7s/fit)
- 34 [32/2] D | raw | policy A | n=400, max_features=sqrt, leaf=3, bootstrap=False (7s/fit)
- 34 [27/7] Q | raw | policy A | n=400, max_features=0.5, leaf=3, bootstrap=False (22s/fit)
- 35 [34/1] Q | raw | policy A | n=400, max_features=sqrt, leaf=8, bootstrap=False (2s/fit)
- 35 [32/3] D | raw | policy A | n=400, max_features=0.2, leaf=8, bootstrap=False (118s/fit)
- 38 [37/1] D | raw | policy A | n=400, max_features=sqrt, leaf=8, bootstrap=False (6s/fit)

## gnb
- 39 [38/1] D | std > pca:16 > std | policy B | var_smoothing=0.01, priors=orig (0s/fit)
- 39 [38/1] D | std > pca:16 > std | policy B | var_smoothing=0.001, priors=orig (0s/fit)
- 40 [40/0] D | std > pca:16 > std | policy B | var_smoothing=0.1, priors=orig (0s/fit)
- 45 [43/2] D | std > pca:32 > std | policy B | var_smoothing=0.01, priors=orig (0s/fit)
- 45 [43/2] D | std > pca:32 > std | policy B | var_smoothing=0.001, priors=orig (0s/fit)
- 46 [45/1] D | std > pca:32 > std | policy B | var_smoothing=0.1, priors=orig (0s/fit)
- 62 [57/5] D | std > pca:8 > std | policy B | var_smoothing=0.1, priors=orig (0s/fit)
- 65 [56/9] D | std > pca:8 > std | policy B | var_smoothing=0.01, priors=orig (0s/fit)
- 65 [56/9] D | std > pca:8 > std | policy B | var_smoothing=0.001, priors=orig (0s/fit)
- 70 [70/0] D | std > pca:32 > std | policy B | var_smoothing=1, priors=orig (0s/fit)
- 73 [73/0] D | std > pca:16 > std | policy B | var_smoothing=1, priors=orig (0s/fit)
- 92 [92/0] D | std > pca:8 > std | policy B | var_smoothing=1, priors=orig (0s/fit)

## hgb
- 22 [17/5] D | raw | policy A | leaves=15, l2=10, iters=300 (21s/fit)
- 22 [16/6] D | raw | policy A | leaves=15, l2=1, iters=300 (20s/fit)
- 24 [18/6] Q | raw | policy A | leaves=15, l2=10, iters=300 (2s/fit)
- 24 [17/7] D | raw | policy A | leaves=15, l2=10, iters=150 (11s/fit)
- 26 [19/7] Q | raw | policy A | leaves=15, l2=10, iters=150 (1s/fit)
- 26 [18/8] Q | raw | policy A | leaves=15, l2=1, iters=300 (2s/fit)
- 27 [20/7] Q | raw | policy A | leaves=7, l2=1, iters=300 (2s/fit)
- 27 [21/6] D | raw | policy A | leaves=7, l2=1, iters=300 (13s/fit)
- 28 [21/7] D | raw | policy A | leaves=7, l2=1, iters=150 (7s/fit)
- 29 [19/10] Q | raw | policy A | leaves=15, l2=1, iters=150 (1s/fit)
- 30 [21/9] D | raw | policy A | leaves=15, l2=1, iters=150 (11s/fit)
- 30 [21/9] Q | raw | policy A | leaves=7, l2=1, iters=150 (1s/fit)

## knn
- 46 [44/2] D | std > pca:32 > l2 | policy O | k=15, weights=uniform (0s/fit)
- 46 [44/2] D | std > pca:32 > l2 | policy O | k=15, weights=distance (0s/fit)
- 53 [43/10] D | std > pca:32 > l2 | policy O | k=3, weights=uniform (0s/fit)
- 53 [43/10] D | std > pca:32 > l2 | policy O | k=3, weights=distance (0s/fit)
- 57 [54/3] D | std > pcaw:16 | policy O | k=3, weights=uniform (0s/fit)
- 57 [54/3] D | std > pcaw:16 | policy O | k=3, weights=distance (0s/fit)
- 59 [59/0] D | std > pcaw:16 | policy O | k=15, weights=distance (0s/fit)
- 59 [59/0] D | std > pcaw:16 | policy O | k=15, weights=uniform (0s/fit)
- 116 [108/8] D | std > pca:64 > lda | policy O | k=15, weights=uniform (0s/fit)
- 130 [103/27] D | std > pca:64 > lda | policy O | k=3, weights=uniform (0s/fit)
- 135 [103/32] D | std > pca:64 > lda | policy O | k=15, weights=distance (0s/fit)
- 149 [100/49] D | std > pca:64 > lda | policy O | k=3, weights=distance (0s/fit)

## lda
- 31 [30/1] D | std > pca:16 | policy B | shrinkage=auto, priors=orig (0s/fit)
- 33 [33/0] D | std > pca:32 | policy B | shrinkage=auto, priors=orig (0s/fit)
- 33 [33/0] D | std > pca:64 | policy B | shrinkage=0.3, priors=orig (0s/fit)
- 33 [33/0] D | std > pca:32 | policy B | shrinkage=0.3, priors=orig (0s/fit)
- 39 [38/1] D | std > pca:16 | policy B | shrinkage=0.3, priors=orig (0s/fit)
- 42 [9/33] D | std > pca:32 | policy B | shrinkage=auto, priors=equal (0s/fit)
- 44 [44/0] D | std > pca:64 | policy B | shrinkage=auto, priors=orig (0s/fit)
- 53 [12/41] D | std > pca:64 | policy B | shrinkage=auto, priors=equal (0s/fit)
- 56 [8/48] D | std > pca:64 | policy B | shrinkage=0.3, priors=equal (0s/fit)
- 57 [8/49] D | std > pca:32 | policy B | shrinkage=0.3, priors=equal (0s/fit)
- 60 [1/59] D | std > pca:16 | policy B | shrinkage=auto, priors=equal (0s/fit)
- 62 [2/60] D | std > pca:16 | policy B | shrinkage=0.3, priors=equal (0s/fit)

## linsvm
- 33 [23/10] lefthog+lbpleft | l1blocks:lefthog+lbpleft > chi2:2 | policy A | C=1 (1s/fit)
- 35 [25/10] lefthog+lbpleft | l1blocks:lefthog+lbpleft > chi2:1 | policy A | C=1 (0s/fit)
- 36 [19/17] D | std > pca:128 > std | policy A | C=0.01 (0s/fit)
- 37 [30/7] lefthog+lbpleft | l1blocks:lefthog+lbpleft > chi2:1 | policy A | C=0.1 (0s/fit)
- 38 [15/23] D | std > pca:128 > std | policy A | C=0.1 (0s/fit)
- 38 [30/8] lefthog+lbpleft | l1blocks:lefthog+lbpleft > chi2:2 | policy A | C=0.1 (1s/fit)
- 41 [12/29] D | std > pca:128 > std | policy A | C=1 (0s/fit)
- 47 [39/8] lefthog | l1blocks:lefthog > chi2:1 | policy A | C=0.1 (0s/fit)
- 50 [39/11] lefthog | l1blocks:lefthog > chi2:2 | policy A | C=0.1 (1s/fit)
- 51 [32/19] lefthog | l1blocks:lefthog > chi2:2 | policy A | C=1 (1s/fit)
- 52 [34/18] lefthog | l1blocks:lefthog > chi2:1 | policy A | C=1 (0s/fit)
- 54 [10/44] D | std > pca:128 > std | policy A | C=1, class_weight=balanced (0s/fit)
- 54 [54/0] lefthog+lbpleft | l1blocks:lefthog+lbpleft > chi2:2 | policy A | C=0.01 (1s/fit)
- 56 [11/45] D | std > pca:128 > std | policy A | C=0.1, class_weight=balanced (0s/fit)
- 56 [11/45] D | std > pca:128 > std | policy A | C=0.01, class_weight=balanced (0s/fit)
- 58 [58/0] lefthog+lbpleft | l1blocks:lefthog+lbpleft > chi2:1 | policy A | C=0.01 (0s/fit)
- 63 [7/56] D | std | policy A | C=0.1 (165s/fit)
- 64 [63/1] lefthog | l1blocks:lefthog > chi2:2 | policy A | C=0.01 (0s/fit)
- 66 [24/42] D | std | policy A | C=1 (5s/fit)
- 68 [7/61] D | std | policy A | C=0.01 (32s/fit)
- 69 [6/63] D | std | policy A | C=0.1, class_weight=balanced (4s/fit)
- 70 [7/63] D | std | policy A | C=0.01, class_weight=balanced (14s/fit)
- 71 [6/65] D | std | policy A | C=1, class_weight=balanced (3s/fit)
- 77 [77/0] lefthog | l1blocks:lefthog > chi2:1 | policy A | C=0.01 (0s/fit)

## logreg
- 24 [10/14] D | std > pca:64 > std | policy A | C=3 (0s/fit)
- 26 [13/13] D | std > pca:64 > std | policy A | C=0.3 (0s/fit)
- 26 [19/7] D | std > pca:64 > std | policy A | C=0.03 (0s/fit)
- 32 [18/14] D | std | policy A | C=0.003 (1s/fit)
- 32 [15/17] D | std > pca:128 > std | policy A | C=0.3 (0s/fit)
- 38 [24/14] D | std > pca:128 > std | policy A | C=0.03 (0s/fit)
- 40 [40/0] D | std > pca:64 > std | policy A | C=0.003 (0s/fit)
- 40 [39/1] D | std > pca:128 > std | policy A | C=0.003 (0s/fit)
- 41 [14/27] D | std > pca:128 > std | policy A | C=3 (0s/fit)
- 45 [19/26] D | std | policy A | C=0.03 (1s/fit)
- 45 [17/28] D | std | policy A | C=0.3 (1s/fit)
- 71 [6/65] D | std | policy A | C=3 (0s/fit)

## mda
- 25 [15/10] D | std > pca:32 > std | policy B | k=2, reg=0.1, priors=orig (0s/fit)
- 39 [26/13] D | std > pca:32 > std | policy B | k=3, reg=0.3, priors=orig (0s/fit)

## mlp
- 20 [11/9] D | std > pca:32 > std | policy A | hidden=[64], alpha=1 (1s/fit)
- 22 [12/10] D | std > pca:32 > std | policy A | hidden=[32], alpha=1 (1s/fit)
- 24 [19/5] D | std > pca:64 > std | policy A | hidden=[64], alpha=1 (1s/fit)
- 25 [19/6] D | std > pca:64 > std | policy A | hidden=[32], alpha=1 (1s/fit)
- 27 [10/17] D | std > pca:32 > std | policy A | hidden=[64], alpha=0.1 (2s/fit)
- 29 [12/17] D | std > pca:32 > std | policy A | hidden=[32], alpha=0.1 (2s/fit)
- 29 [18/11] D | std > pca:64 > std | policy A | hidden=[64], alpha=0.1 (2s/fit)
- 31 [31/0] D | std > pca:32 > std | policy A | hidden=[32], alpha=10 (1s/fit)
- 32 [32/0] D | std > pca:32 > std | policy A | hidden=[64], alpha=10 (1s/fit)
- 33 [19/14] D | std > pca:64 > std | policy A | hidden=[32], alpha=0.1 (2s/fit)
- 40 [40/0] D | std > pca:64 > std | policy A | hidden=[32], alpha=10 (1s/fit)
- 40 [40/0] D | std > pca:64 > std | policy A | hidden=[64], alpha=10 (1s/fit)

## qda
- 18 [12/6] D | std > pca:32 | policy B | reg=0.5, priors=orig (0s/fit)
- 19 [14/5] D | std > pca:32 | policy B | reg=0.9, priors=equal (0s/fit)
- 21 [17/4] D | std > pca:32 | policy B | reg=0.9, priors=orig (0s/fit)
- 22 [11/11] D | std > pca:32 | policy B | reg=0.5, priors=equal (0s/fit)
- 29 [20/9] D | std > pca:16 | policy B | reg=0.9, priors=orig (0s/fit)
- 31 [20/11] D | std > pca:16 | policy B | reg=0.9, priors=equal (0s/fit)
- 32 [19/13] D | std > pca:16 | policy B | reg=0.5, priors=orig (0s/fit)
- 42 [12/30] D | std > pca:16 | policy B | reg=0.5, priors=equal (0s/fit)
- 56 [26/30] D | std > pca:8 | policy B | reg=0.5, priors=orig (0s/fit)
- 59 [25/34] D | std > pca:8 | policy B | reg=0.9, priors=orig (0s/fit)
- 64 [24/40] D | std > pca:8 | policy B | reg=0.9, priors=equal (0s/fit)
- 81 [17/64] D | std > pca:8 | policy B | reg=0.5, priors=equal (0s/fit)

## rf
- 37 [34/3] D | raw | policy A | n=300, max_features=sqrt, leaf=1 (26s/fit)
- 37 [33/4] D | raw | policy A | n=300, max_features=sqrt, leaf=3 (24s/fit)
- 37 [31/6] D | raw | policy A | n=300, max_features=0.2, leaf=3 (383s/fit)
- 38 [34/4] D | raw | policy A | n=300, max_features=sqrt, leaf=8 (22s/fit)
- 40 [32/8] D | raw | policy A | n=300, max_features=0.2, leaf=1 (456s/fit)
- 41 [34/7] Q | raw | policy A | n=300, max_features=sqrt, leaf=8 (5s/fit)
- 42 [35/7] Q | raw | policy A | n=300, max_features=sqrt, leaf=1 (8s/fit)
- 42 [35/7] Q | raw | policy A | n=300, max_features=sqrt, leaf=3 (6s/fit)
- 43 [35/8] D | raw | policy A | n=300, max_features=0.2, leaf=8 (296s/fit)
- 43 [27/16] Q | raw | policy A | n=300, max_features=0.5, leaf=3 (110s/fit)
- 44 [27/17] Q | raw | policy A | n=300, max_features=0.5, leaf=1 (118s/fit)
- 45 [27/18] Q | raw | policy A | n=300, max_features=0.5, leaf=8 (83s/fit)

## svm
- 20 [15/5] D | std > pca:64 | policy A | C=1, gmult=1 (0s/fit)
- 22 [18/4] D | std > pca:128 | policy A | C=1, gmult=1 (0s/fit)
- 22 [19/3] D | std > pca:192 | policy A | C=10, gmult=2, class_weight=balanced (1s/fit)
- 22 [18/4] D | std > pca:64 | policy A | C=1, gmult=0.3 (0s/fit)
- 22 [16/6] D | std > pca:128 | policy A | C=10, gmult=1 (0s/fit)
- 22 [16/6] D | std > pca:128 | policy A | C=100, gmult=1 (0s/fit)
- 24 [13/11] D | std > pca:128 | policy A | C=10, gmult=0.3 (0s/fit)
- 24 [14/10] D | std > pca:64 | policy A | C=10, gmult=1 (0s/fit)
- 24 [14/10] D | std > pca:64 | policy A | C=100, gmult=1 (0s/fit)
- 24 [10/14] D | std > pca:64 | policy A | C=100, gmult=0.3 (0s/fit)
- 24 [12/12] D | std > pca:64 | policy A | C=10, gmult=0.3 (0s/fit)
- 26 [13/13] D | std > pca:128 | policy A | C=100, gmult=0.3 (0s/fit)
- 27 [18/9] D | std > pca:128 | policy A | C=1, gmult=0.3 (0s/fit)
- 37 [25/12] digit | std > pca:192 | policy A | C=10, gmult=1, class_weight=balanced (1s/fit)

Extra probes I added: MDA (Gaussian mixture per class, sklearn GaussianMixture full covariance, reg_covar added to the diagonal,
on std > pca:32 > std): k=2 reg=0.1 -> 25 [15/10]; k=3 reg=0.3 -> 39 [26/13].
First honest votes (stack.py: weights fitted on grouped 3-fold inner out-of-fold scores of the outer training originals only):
QDA(best) + logistic(best): stacked logistic 15 [12/3]; mean of calibrated probabilities 15 [12/3]; QDA alone calibrated 18 [14/4].

YOUR TASK (<= 70 lines, concrete numbers):
1. Per family: was its environment fair (features, preparation, policy, weights, priors)? If not, what exactly to change.
2. Round-2 grid per family that is still worth tuning (<= 8 settings each, around its best; say "drop" or "done" otherwise).
   Note QDA improved 8 -> 16 -> 32 dims; MLP best at pca:32; SVM best at pca:64 C=1; HGB best with 15 leaves, 300 iterations.
3. Feature-set ideas for 20 vs 30 for the families that use them best (cheap, concrete, with sizes), if any.
4. Which votes / stacks to try (members + how), given the error directions above (some families err 20->30, others 30->20).
5. Given the noise (6 Speed-20 sign-folds), should finalists be confirmed on all 25 folds earlier, and how many per family?
Verify my numbers against nothing you cannot read; say plainly where you are guessing.
