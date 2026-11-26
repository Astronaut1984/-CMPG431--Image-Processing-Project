JUDGE 1 (5-class) critique, round 1 on all 25 folds. Your protocol: codex/free_r3_pair_answer.md section 3 (followed, with two run-time
deviations below). Code: Techniques/free.py (run_group / oof_group now share one fitted preparation per fold across settings with the
same steps; verified identical predictions), stack.py, free_select.py (your two-finalist rule), free_jobs.py (r1_s1, r3_s1).
Judge 2 frozen = round-3 best three + templates (svm lefthog+anchor P96, qda lefthog+anchor+ink P32, mlp D SP32) with combiner C=1.

DEV5: rf/et on T/Tp were moved back to the 5-fold screen: their 25-fold group ran 1.5 h without finishing one feature set (~3 h each),
  and the round-1 5-fold screen gave rf T 199 mistakes (84 outside the pair) vs ~54 for the SVM on the same folds.
DEV6: QDA and Gaussian NB finalists were not given inner scores / pipelines: their best outside-pair counts are 121 and 273 vs 50.
Still running: the 5-fold screen of HGB / CatBoost (hog, T, Tp) and rf/et (hog, T, Tp); then logistic / linear SVM on the full
standardised 4,544 (Z) and the chi-squared maps ("heavy" list).

25-fold results (total mistakes over 25 folds = all pool photos of 5 splits; in brackets mistakes outside the Speed 20/30 pair,
which judge 2 cannot fix). Shipped judge 1 = svm hog P192 C10 gmult1 balanced: 271 (50).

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

## knn
- 219 (53) hog | std > pca:192 > lda | policy O | k=15, weights=distance
- 221 (53) hog | std > pca:192 > lda | policy O | k=15, weights=uniform
- 226 (59) hog | std > pca:192 > lda | policy O | k=3, weights=distance
- 230 (63) hog | std > pca:192 > lda | policy O | k=3, weights=uniform
- 599 (139) hog | std > pca:64 > l2 | policy O | k=15, weights=uniform
- 603 (145) hog | std > pca:64 > l2 | policy O | k=15, weights=distance
- 629 (178) hog | std > pca:64 > l2 | policy O | k=3, weights=distance
- 634 (167) hog | std > pca:64 > l2 | policy O | k=3, weights=uniform
- 852 (294) hog | std > pcaw:32 | policy O | k=15, weights=distance
- 870 (307) hog | std > pcaw:32 | policy O | k=15, weights=uniform
- 1016 (414) hog | std > pcaw:32 | policy O | k=3, weights=distance
- 1061 (438) hog | std > pcaw:32 | policy O | k=3, weights=uniform

## lda
- 219 (57) hog | std > pca:384 | policy B | shrinkage=auto, priors=equal
- 233 (55) hog | std > pca:384 | policy B | shrinkage=0.3, priors=equal
- 244 (76) hog | std > pca:384 | policy B | shrinkage=auto, priors=orig
- 245 (69) hog | std > pca:192 | policy B | shrinkage=auto, priors=orig
- 252 (67) hog | std > pca:384 | policy B | shrinkage=0.3, priors=orig
- 254 (60) hog | std > pca:192 | policy B | shrinkage=auto, priors=equal
- 268 (69) hog | std > pca:192 | policy B | shrinkage=0.3, priors=orig
- 284 (56) hog | std > pca:192 | policy B | shrinkage=0.3, priors=equal
- 431 (87) hog | std > pca:64 | policy B | shrinkage=auto, priors=orig
- 457 (86) hog | std > pca:64 | policy B | shrinkage=0.3, priors=orig
- 582 (91) hog | std > pca:64 | policy B | shrinkage=auto, priors=equal
- 678 (96) hog | std > pca:64 | policy B | shrinkage=0.3, priors=equal

## logreg
- 322 (87) hog | std > pca:384 > std | policy A | C=0.01, class_weight=None
- 329 (87) hog | std > pca:384 > std | policy A | C=0.001, class_weight=None
- 357 (107) hog | std > pca:384 > std | policy A | C=0.1, class_weight=None
- 394 (137) hog | std > pca:384 > std | policy A | C=1, class_weight=None

## mlp
- 302 (76) hog | std > pca:128 > std | policy A | hidden=[64], alpha=0.1
- 302 (83) hog | std > pca:128 > std | policy A | hidden=[128], alpha=0.1
- 306 (81) hog | std > pca:128 > std | policy A | hidden=[128], alpha=1
- 312 (81) hog | std > pca:128 > std | policy A | hidden=[64], alpha=1
- 366 (100) hog | std > pca:128 > std | policy A | hidden=[64], alpha=10
- 377 (104) hog | std > pca:128 > std | policy A | hidden=[128], alpha=10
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

## svm
- 266 (52) hog | std > pca:192 | policy A | C=1, gmult=0.3, class_weight=None
- 271 (50) hog | std > pca:192 | policy A | C=100, gmult=1, class_weight=None
- 271 (50) hog | std > pca:192 | policy A | C=10, gmult=1, class_weight=None
- 271 (50) hog | std > pca:192 | policy A | C=10, gmult=1, class_weight=balanced
- 271 (50) hog | std > pca:192 | policy A | C=1, gmult=1, class_weight=None
- 280 (60) hog | std > pca:192 | policy A | C=10, gmult=0.3, class_weight=None
- 288 (65) hog | std > pca:192 | policy A | C=100, gmult=0.3, class_weight=None
- 356 (73) U | std > pca:192 | policy A | C=1, gmult=1, class_weight=None
- 367 (94) U | std > pca:192 | policy A | C=1, gmult=0.3, class_weight=None
- 375 (76) U | std > pca:192 | policy A | C=10, gmult=1, class_weight=None
- 375 (76) U | std > pca:192 | policy A | C=100, gmult=1, class_weight=None
- 400 (104) U | std > pca:192 | policy A | C=10, gmult=0.3, class_weight=None
- 419 (109) U | std > pca:192 | policy A | C=100, gmult=0.3, class_weight=None

Each finalist as judge 1 in the complete pipeline (judge 2 frozen, combiner refitted on that judge 1's inner scores), 25 folds:
judge 1 = svm hog std > pca:192 A {'C': 10, 'gmult': 1, 'class_weight': 'balanced'}: errors 96, outside pair 50, 20->30 31, 30->20 15
judge 1 = knn hog std > pca:192 > lda O {'k': 15, 'weights': 'distance'}: errors 101, outside pair 53, 20->30 33, 30->20 15
judge 1 = knn hog std > pca:192 > lda O {'k': 15, 'weights': 'uniform'}: errors 101, outside pair 53, 20->30 33, 30->20 15
judge 1 = lda hog std > pca:384 B {'shrinkage': 0.3, 'priors': 'equal'}: errors 107, outside pair 55, 20->30 30, 30->20 22
judge 1 = lda hog std > pca:384 B {'shrinkage': 'auto', 'priors': 'equal'}: errors 112, outside pair 57, 20->30 30, 30->20 25
judge 1 = logreg hog std > pca:384 > std A {'C': 0.01}: errors 137, outside pair 87, 20->30 33, 30->20 17
judge 1 = logreg hog std > pca:384 > std A {'C': 0.001}: errors 133, outside pair 87, 20->30 33, 30->20 13
judge 1 = mlp hog std > pca:128 > std A {'hidden': [64], 'alpha': 0.1}: errors 125, outside pair 76, 20->30 33, 30->20 16
judge 1 = mlp hog std > pca:128 > std A {'hidden': [128], 'alpha': 1}: errors 130, outside pair 81, 20->30 35, 30->20 14
judge 1 = svm hog std > pca:192 A {'C': 100, 'gmult': 1}: errors 96, outside pair 50, 20->30 31, 30->20 15
judge 1 = svm hog std > pca:192 A {'C': 1, 'gmult': 0.3}: errors 96, outside pair 52, 20->30 30, 30->20 14

Judge-1 votes (members' calibration / stack fitted on inner OOF only; vote = routing decision; in the pipeline the combiner gets every
member's own 20-vs-30 opinion + judge 2): "vote" = judge 1 alone, "pipe" = complete pipeline. knn = hog P192 > LDA k15 distance (O);
lda = hog P384 shrinkage 0.3 equal priors (B); mlp = hog SP128 h64 alpha 0.1 (A).
- judge 1 = vote svm+knn+lda+mlp stack: 92 (42), 20->30 29, 30->20 21
- judge-1 svm+lda mean: 245 (40), 20->30 178, 30->20 27
- judge 1 = vote svm+lda stack: 95 (41), 20->30 30, 30->20 24
- judge 1 = vote svm+knn stack: 92 (43), 20->30 29, 30->20 20
- judge 1 = vote svm+lda mean: 93 (40), 20->30 30, 30->20 23
- judge-1 svm+lda stack: 246 (41), 20->30 79, 30->20 126
- judge 1 = vote svm+knn+lda stack: 92 (42), 20->30 29, 30->20 21
- judge-1 svm+knn mean: 236 (49), 20->30 177, 30->20 10
- judge-1 svm+knn+lda mean: 190 (41), 20->30 126, 30->20 23
- judge 1 = vote svm+knn+lda+mlp mean: 87 (37), 20->30 29, 30->20 21
- judge-1 svm+knn stack: 223 (43), 20->30 111, 30->20 69
- judge-1 svm+knn+lda+mlp stack: 241 (42), 20->30 94, 30->20 105
- judge 1 = vote svm+knn mean: 98 (49), 20->30 29, 30->20 20
- judge-1 svm+knn+lda+mlp mean: 190 (37), 20->30 121, 30->20 32
- judge 1 = vote svm+knn+lda mean: 92 (41), 20->30 29, 30->20 22
- judge-1 svm+knn+lda stack: 242 (42), 20->30 87, 30->20 113

YOUR TASK (<= 60 lines, concrete):
1. Per judge-1 family still alive (SVM, LDA, kNN-on-LDA, MLP, logistic): fair environment? Round-2 grid on 25 folds (<= 8 each), e.g. LDA kept
   improving 64 -> 192 -> 384 dims (no-PCA shrinkage LDA on 4,544 is feasible), kNN on the LDA embedding was second best.
2. Judge-1 votes: which members and mean vs stack, given mean routed better in the pipeline; pre-register <= 6 vote pipelines.
3. Is the heavy list (logistic / linear SVM on full Z(4,544) with all copies, chi-squared maps) worth ~several hours given SP384 logistic
   gave 322 (87)? Keep, trim, or drop (say which settings).
4. Anything unfair in comparing judge-1 candidates (e.g. different training policies A/B/O, priors, the 20-vs-30 input to the combiner).
