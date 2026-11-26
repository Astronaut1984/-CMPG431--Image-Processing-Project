JUDGE 1 critique, ROUND 2 (all 25 folds). Your round-1 answer: codex/free_s1_r1_answer.md (followed: your round-2 grids, the 6 pre-registered
vote pipelines, the trimmed heavy list; the selector bug you found was fixed). Judge 2 frozen as before. Code: Techniques/free.py, stack.py,
free_select.py, free_jobs.py. Reference: shipped judge 1 (svm hog P192 C10 g1 balanced) = 271 (50) alone, 96 (50) in the pipeline.

New since round 1:
- Tree families' 25-fold confirmation (finalists from the 5-fold screen): the screen was misleading again: ET hog sqrt O 117 (6) on 5 folds
  -> 509 (74) on 25 folds; HGB 76 (13) -> 309 (83); CatBoost depth4 90 (18) -> 345 (112); RF 105 (15) -> 448 (104).
  (On the same 5 folds the shipped SVM is 65 (8).)
- Screen of linear SVMs: Z(4,544) A C0.001 90 (16), C0.01 94 (18); block-L1 + additive chi2 (O): steps1 C0.01 196 (17), steps1 C0.1 164 (6),
  steps2 C0.1 150 (5). Confirmed on 25 folds: chi2 steps2 C0.1 602 (45), steps1 C0.1 685 (45) - fewest mistakes outside the pair of all.
- Logistic on full Z(4,544) A (3 settings): started, still queued (memory-heavy, slow).

Every 5-class setting on all 25 folds (mistakes, in brackets outside the Speed 20/30 pair):

## cat
- 345 (112) hog | raw | policy O | iters=600, lr=0.07, depth=4, l2=3, borders=64, subsample=0.8, weights=None
- 348 (120) hog | raw | policy O | iters=600, lr=0.07, depth=6, l2=3, borders=64, subsample=0.8, weights=None

## et
- 383 (104) hog | raw | policy O | n=400, max_features=0.15, leaf=1, bootstrap=False, class_weight=None
- 509 (74) hog | raw | policy O | n=400, max_features=sqrt, leaf=1, bootstrap=False, class_weight=None

## gnb
- 1043 (769) hog | std > pca:64 > std | policy B | var_smoothing=0.1, priors=orig
- 1051 (273) hog | std > pca:16 > std | policy B | var_smoothing=1, priors=orig
- 1059 (340) hog | std > pca:32 > std | policy B | var_smoothing=1, priors=orig
- 1214 (962) hog | std > pca:64 > std | policy B | var_smoothing=0.01, priors=orig
- 1243 (987) hog | std > pca:64 > std | policy B | var_smoothing=0.001, priors=orig
- 1357 (720) hog | std > pca:32 > std | policy B | var_smoothing=0.1, priors=orig
- 1560 (930) hog | std > pca:32 > std | policy B | var_smoothing=0.01, priors=orig
- 1563 (826) hog | std > pca:16 > std | policy B | var_smoothing=0.1, priors=orig
- 1591 (963) hog | std > pca:32 > std | policy B | var_smoothing=0.001, priors=orig
- 1759 (1021) hog | std > pca:16 > std | policy B | var_smoothing=0.01, priors=orig
- 1773 (1039) hog | std > pca:16 > std | policy B | var_smoothing=0.001, priors=orig
- 1853 (1434) hog | std > pca:64 > std | policy B | var_smoothing=1, priors=orig

## hgb
- 309 (83) hog | raw | policy O | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=1, iters=300, class_weight=None
- 325 (96) hog | raw | policy O | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=1, iters=150, class_weight=None

## knn
- 205 (54) hog | std > pca:384 > lda | policy O | k=7, weights=distance
- 205 (54) hog | std > pca:384 > lda | policy O | k=15, weights=distance
- 215 (56) hog | std > pca:192 > lda | policy B | k=15, weights=distance
- 218 (62) hog | std > pca:384 > lda | policy O | k=31, weights=distance
- 219 (53) hog | std > pca:192 > lda | policy O | k=15, weights=distance
- 219 (58) hog | std > pca:192 > lda | policy O | k=7, weights=distance
- 221 (51) hog | std > pca:192 > lda | policy O | k=31, weights=distance
- 221 (53) hog | std > pca:192 > lda | policy O | k=15, weights=uniform
- 226 (59) hog | std > pca:192 > lda | policy O | k=3, weights=distance
- 230 (63) hog | std > pca:192 > lda | policy O | k=3, weights=uniform
- 599 (139) hog | std > pca:64 > l2 | policy O | k=15, weights=uniform
- 603 (145) hog | std > pca:64 > l2 | policy O | k=15, weights=distance
- 629 (178) hog | std > pca:64 > l2 | policy O | k=3, weights=distance
- 634 (167) hog | std > pca:64 > l2 | policy O | k=3, weights=uniform
- 852 (294) hog | std > pcaw:32 | policy O | k=15, weights=distance
- 870 (307) hog | std > pcaw:32 | policy O | k=15, weights=uniform
- 972 (139) hog | std > pca:768 > lda | policy O | k=15, weights=distance
- 1016 (414) hog | std > pcaw:32 | policy O | k=3, weights=distance
- 1061 (438) hog | std > pcaw:32 | policy O | k=3, weights=uniform

## lda
- 219 (57) hog | std > pca:384 | policy B | shrinkage=auto, priors=equal
- 222 (57) hog | std > pca:768 | policy B | shrinkage=auto, priors=equal
- 226 (56) hog | std > pca:768 | policy B | shrinkage=0.3, priors=equal
- 229 (73) hog | std | policy B | shrinkage=0.3, priors=equal
- 233 (55) hog | std > pca:384 | policy B | shrinkage=0.3, priors=equal
- 239 (59) hog | std > pca:384 | policy B | shrinkage=0.1, priors=equal
- 244 (76) hog | std > pca:384 | policy B | shrinkage=auto, priors=orig
- 245 (69) hog | std > pca:192 | policy B | shrinkage=auto, priors=orig
- 252 (67) hog | std > pca:384 | policy B | shrinkage=0.3, priors=orig
- 254 (60) hog | std > pca:192 | policy B | shrinkage=auto, priors=equal
- 261 (92) hog | std | policy B | shrinkage=auto, priors=equal
- 262 (59) hog | std > pca:384 | policy B | shrinkage=0.6, priors=equal
- 268 (69) hog | std > pca:192 | policy B | shrinkage=0.3, priors=orig
- 284 (56) hog | std > pca:192 | policy B | shrinkage=0.3, priors=equal
- 431 (87) hog | std > pca:64 | policy B | shrinkage=auto, priors=orig
- 457 (86) hog | std > pca:64 | policy B | shrinkage=0.3, priors=orig
- 582 (91) hog | std > pca:64 | policy B | shrinkage=auto, priors=equal
- 678 (96) hog | std > pca:64 | policy B | shrinkage=0.3, priors=equal

## linsvm
- 602 (45) hog | l1blocks:hog > chi2:2 | policy O | C=0.1, class_weight=None
- 685 (45) hog | l1blocks:hog > chi2:1 | policy O | C=0.1, class_weight=None

## logreg
- 307 (82) hog | std > pca:384 > std | policy A | C=0.003, class_weight=None
- 322 (87) hog | std > pca:384 > std | policy A | C=0.01, class_weight=None
- 329 (87) hog | std > pca:384 > std | policy A | C=0.001, class_weight=None
- 334 (94) hog | std > pca:384 > std | policy A | C=0.03, class_weight=None
- 347 (106) hog | std > pca:768 > std | policy A | C=0.01, class_weight=None
- 349 (104) hog | std > pca:768 > std | policy A | C=0.001, class_weight=None
- 357 (107) hog | std > pca:384 > std | policy A | C=0.1, class_weight=None
- 394 (137) hog | std > pca:384 > std | policy A | C=1, class_weight=None
- 409 (112) hog | std > pca:384 > std | policy A | C=0.0003, class_weight=None

## mlp
- 302 (76) hog | std > pca:128 > std | policy A | hidden=[64], alpha=0.1
- 302 (83) hog | std > pca:128 > std | policy A | hidden=[128], alpha=0.1
- 306 (81) hog | std > pca:128 > std | policy A | hidden=[128], alpha=1
- 312 (81) hog | std > pca:128 > std | policy A | hidden=[64], alpha=1
- 314 (80) hog | std > pca:128 > std | policy B | hidden=[64], alpha=0.1
- 328 (86) hog | std > pca:128 > std | policy A | hidden=[64], alpha=0.01
- 340 (104) hog | std > pca:256 > std | policy A | hidden=[64], alpha=0.1
- 349 (122) hog | std > pca:256 > std | policy A | hidden=[64], alpha=0.01
- 354 (60) hog | std > pca:64 > std | policy A | hidden=[64], alpha=0.1
- 366 (100) hog | std > pca:128 > std | policy A | hidden=[64], alpha=10
- 377 (104) hog | std > pca:128 > std | policy A | hidden=[128], alpha=10
- 381 (79) hog | std > pca:64 > std | policy A | hidden=[64], alpha=0.01
- 433 (143) U | std > pca:128 > std | policy A | hidden=[64], alpha=1
- 435 (147) U | std > pca:128 > std | policy A | hidden=[128], alpha=1
- 439 (135) U | std > pca:128 > std | policy A | hidden=[64], alpha=0.1
- 456 (134) U | std > pca:128 > std | policy A | hidden=[128], alpha=0.1
- 493 (167) U | std > pca:128 > std | policy A | hidden=[64], alpha=10
- 509 (175) U | std > pca:128 > std | policy A | hidden=[128], alpha=10

## qda
- 519 (126) hog | std > pca:64 | policy B | reg=0.5, priors=equal
- 535 (125) hog | std > pca:64 | policy B | reg=0.5, priors=orig
- 560 (167) hog | std > pca:64 | policy B | reg=0.9, priors=equal
- 571 (167) hog | std > pca:64 | policy B | reg=0.9, priors=orig
- 631 (121) hog | std > pca:32 | policy B | reg=0.5, priors=orig
- 657 (121) hog | std > pca:32 | policy B | reg=0.5, priors=equal
- 730 (151) hog | std > pca:32 | policy B | reg=0.9, priors=orig
- 743 (151) hog | std > pca:32 | policy B | reg=0.9, priors=equal
- 1043 (210) hog | std > pca:16 | policy B | reg=0.5, priors=orig
- 1197 (249) hog | std > pca:16 | policy B | reg=0.9, priors=orig
- 1353 (247) hog | std > pca:16 | policy B | reg=0.9, priors=equal
- 1531 (208) hog | std > pca:16 | policy B | reg=0.5, priors=equal

## rf
- 429 (128) hog | raw | policy O | n=300, max_features=0.05, leaf=1, class_weight=None
- 448 (104) hog | raw | policy O | n=300, max_features=sqrt, leaf=1, class_weight=None

## svm
- 263 (51) hog | std > pca:192 | policy A | C=0.3, gmult=0.3, class_weight=None
- 266 (52) hog | std > pca:192 | policy A | C=1, gmult=0.3, class_weight=None
- 269 (48) hog | std > pca:128 | policy A | C=1, gmult=1, class_weight=None
- 271 (50) hog | std > pca:192 | policy A | C=100, gmult=1, class_weight=None
- 271 (50) hog | std > pca:192 | policy A | C=10, gmult=1, class_weight=None
- 271 (50) hog | std > pca:192 | policy A | C=10, gmult=1, class_weight=balanced
- 271 (50) hog | std > pca:192 | policy A | C=1, gmult=1, class_weight=None
- 273 (59) hog | std > pca:384 | policy A | C=1, gmult=0.3, class_weight=None
- 276 (47) hog | std > pca:128 | policy A | C=10, gmult=1, class_weight=None
- 276 (53) hog | std > pca:384 | policy A | C=1, gmult=1, class_weight=None
- 277 (51) hog | std > pca:384 | policy A | C=10, gmult=1, class_weight=None
- 280 (60) hog | std > pca:192 | policy A | C=10, gmult=0.3, class_weight=None
- 288 (65) hog | std > pca:192 | policy A | C=100, gmult=0.3, class_weight=None
- 356 (73) U | std > pca:192 | policy A | C=1, gmult=1, class_weight=None
- 367 (94) U | std > pca:192 | policy A | C=1, gmult=0.3, class_weight=None
- 375 (76) U | std > pca:192 | policy A | C=10, gmult=1, class_weight=None
- 375 (76) U | std > pca:192 | policy A | C=100, gmult=1, class_weight=None
- 400 (104) U | std > pca:192 | policy A | C=10, gmult=0.3, class_weight=None
- 419 (109) U | std > pca:192 | policy A | C=100, gmult=0.3, class_weight=None

Each family's finalists as judge 1 in the complete pipeline (judge 2 frozen, combiner refitted per judge 1), 25 folds:
- 87 (37) [29/21] judge 1 = vote svm+knn+lda+mlp mean
- 87 (37) [29/21] v1 svm+knn+lda+mlp mean (primary)
- 88 (37) [38/13] v5 four mean, no judge-1 input
- 91 (40) [38/13] v6 svm+lda mean, no judge-1 input
- 92 (41) [29/22] v3 svm+knn+lda mean
- 92 (41) [29/22] judge 1 = vote svm+knn+lda mean
- 92 (42) [29/21] judge 1 = vote svm+knn+lda+mlp stack
- 92 (42) [29/21] judge 1 = vote svm+knn+lda stack
- 92 (42) [29/21] v4 svm+knn+lda+mlp stack
- 92 (43) [29/20] judge 1 = vote svm+knn stack
- 93 (40) [30/23] v2 svm+lda mean
- 93 (40) [30/23] judge 1 = vote svm+lda mean
- 95 (41) [30/24] judge 1 = vote svm+lda stack
- 95 (45) [36/14] judge 1 = linsvm chi2:2 C0.1 O
- 95 (45) [35/15] judge 1 = linsvm chi2:1 C0.1 O
- 96 (47) [33/16] judge 1 = svm hog std > pca:128 A {'C': 10, 'gmult': 1}
- 96 (50) [31/15] judge 1 = svm hog std > pca:192 A {'C': 100, 'gmult': 1}
- 96 (50) [31/15] judge 1 = svm hog std > pca:192 A {'C': 10, 'gmult': 1, 'class_weight': 'balanced'}
- 96 (51) [32/13] judge 1 = svm hog std > pca:192 A {'C': 0.3, 'gmult': 0.3}
- 96 (52) [30/14] judge 1 = svm hog std > pca:192 A {'C': 1, 'gmult': 0.3}
- 98 (49) [29/20] judge 1 = vote svm+knn mean
- 99 (51) [33/15] judge 1 = knn hog std > pca:192 > lda O {'k': 31, 'weights': 'distance'}
- 99 (54) [30/15] judge 1 = knn hog std > pca:384 > lda O {'k': 7, 'weights': 'distance'}
- 101 (53) [33/15] judge 1 = knn hog std > pca:192 > lda O {'k': 15, 'weights': 'uniform'}
- 101 (53) [33/15] judge 1 = knn hog std > pca:192 > lda O {'k': 15, 'weights': 'distance'}
- 107 (55) [30/22] judge 1 = lda hog std > pca:384 B {'shrinkage': 0.3, 'priors': 'equal'}
- 110 (60) [33/17] judge 1 = mlp hog std > pca:64 > std A {'hidden': [64], 'alpha': 0.1}
- 112 (57) [30/25] judge 1 = lda hog std > pca:384 B {'shrinkage': 'auto', 'priors': 'equal'}
- 123 (74) [37/12] judge 1 = et hog raw O {'n': 400, 'max_features': 'sqrt', 'leaf': 1, 'bootstrap': False}
- 125 (76) [33/16] judge 1 = mlp hog std > pca:128 > std A {'hidden': [64], 'alpha': 0.1}
- 130 (81) [35/14] judge 1 = mlp hog std > pca:128 > std A {'hidden': [128], 'alpha': 1}
- 130 (82) [33/15] judge 1 = logreg hog std > pca:384 > std A {'C': 0.003}
- 132 (83) [34/15] judge 1 = hgb hog raw O {'lr': 0.08, 'bins': 63, 'min_leaf': 20, 'leaves': 15, 'l2': 1, 'iters': 300}
- 133 (87) [33/13] judge 1 = logreg hog std > pca:384 > std A {'C': 0.001}
- 137 (87) [33/17] judge 1 = logreg hog std > pca:384 > std A {'C': 0.01}
- 145 (96) [33/16] judge 1 = hgb hog raw O {'lr': 0.08, 'bins': 63, 'min_leaf': 20, 'leaves': 15, 'l2': 1, 'iters': 150}
- 152 (104) [35/13] judge 1 = et hog raw O {'n': 400, 'max_features': 0.15, 'leaf': 1, 'bootstrap': False}
- 152 (104) [36/12] judge 1 = rf hog raw O {'n': 300, 'max_features': 'sqrt', 'leaf': 1}
- 160 (112) [33/15] judge 1 = cat hog raw O {'iters': 600, 'lr': 0.07, 'depth': 4, 'l2': 3, 'borders': 64, 'subsample': 0.8, 'weights': None}
- 169 (120) [33/16] judge 1 = cat hog raw O {'iters': 600, 'lr': 0.07, 'depth': 6, 'l2': 3, 'borders': 64, 'subsample': 0.8, 'weights': None}
- 177 (128) [36/13] judge 1 = rf hog raw O {'n': 300, 'max_features': 0.05, 'leaf': 1}
(v1..v6 = your 6 pre-registered judge-1 vote pipelines with round-1 members: svm = shipped, knn = P192>LDA k15 O, lda = P384 sh0.3 equal B,
mlp = SP128 h64 a0.1 A.) v1 vs the single-SVM pipeline: better on 4 of 5 splits, worse on new08_s0 (19 vs 12); fixes 24 photos, adds 15.

YOUR TASK (<= 50 lines):
1. Is judge 1 done per family, or is one more bounded round justified (which settings, <= 8 total)? Should the Z-logistic heavy run continue?
2. Pre-register the FINAL judge-1 vote pipelines (<= 6), now that the chi2 linear SVM (45 outside the pair, very different errors) and
   round-2 settings exist. Say members (exact settings above), mean vs stack, j1_input. Include v1 unchanged as the reference.
3. Pre-register the rule that picks ONE frozen pipeline among them (and vs v1 / the single-SVM pipeline) before the one-time test
   (5 split tests + outside test). E.g. lowest 25-fold mistakes, ties -> fewer members; or a margin rule given selection noise.
4. Anything that makes these comparisons unfair (e.g. chi2 trained on originals only, votes having more judge-1 inputs).
