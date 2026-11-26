# Free search summary (tune folds, 211 settings)

## Judge 2 (Speed 20 vs 30, true 20/30 photos)

| Family | Settings | Best mistakes | 20->30 / 30->20 | Best setting | 2nd best | Fit s per fold |
|---|---:|---:|---:|---|---|---:|
| svm | 20 | 18 | 15 / 3 | lefthog+anchor | std > pca:64 | policy A | C=1, gmult=1, class_weight=None | 20: D | std > pca:64 | policy A | C=1, gmult=1, class_weight=None | 0 |
| qda | 19 | 18 | 15 / 3 | lefthog+anchor | std > pca:32 | policy B | reg=0.5, priors=orig | 18: D | std > pca:32 | policy B | reg=0.5, priors=orig | 0 |
| mlp | 18 | 19 | 12 / 7 | D | std > pca:32 > std | policy A | hidden=[32], alpha=3 | 20: D | std > pca:32 > std | policy A | hidden=[64], alpha=1 | 1 |
| logreg | 19 | 22 | 9 / 13 | D | std > pca:64 > std | policy A | C=10, class_weight=None | 24: D | std > pca:48 > std | policy A | C=1, class_weight=None | 0 |
| hgb | 18 | 22 | 17 / 5 | D | raw | policy A | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=10, iters=300, class_weight=None | 22: D | raw | policy A | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=1, iters=300, class_weight=None | 21 |
| mda | 9 | 25 | 15 / 10 | D | std > pca:32 > std | policy B | k=2, reg=0.1, priors=orig | 28: D | std > pca:32 > std | policy B | k=2, reg=0.03, priors=orig | 0 |
| cat | 18 | 27 | 23 / 4 | D | raw | policy A | iters=600, lr=0.07, depth=3, l2=15, borders=64, subsample=0.8, weights=None | 27: Q | raw | policy A | iters=600, lr=0.07, depth=3, l2=15, borders=64, subsample=0.8, weights=None | 32 |
| et | 17 | 29 | 29 / 0 | Q | raw | policy A | n=400, max_features=sqrt, leaf=3, bootstrap=False, class_weight=None | 31: Q | raw | policy A | n=400, max_features=sqrt, leaf=1, bootstrap=False, class_weight=None | 2 |
| lda | 12 | 31 | 30 / 1 | D | std > pca:16 | policy B | shrinkage=auto, priors=orig | 33: D | std > pca:32 | policy B | shrinkage=auto, priors=orig | 0 |
| linsvm | 24 | 33 | 23 / 10 | lefthog+lbpleft | l1blocks:lefthog+lbpleft > chi2:2 | policy A | C=1, class_weight=None | 35: lefthog+lbpleft | l1blocks:lefthog+lbpleft > chi2:1 | policy A | C=1, class_weight=None | 1 |
| rf | 12 | 37 | 34 / 3 | D | raw | policy A | n=300, max_features=sqrt, leaf=1, class_weight=None | 37: D | raw | policy A | n=300, max_features=sqrt, leaf=3, class_weight=None | 26 |
| gnb | 12 | 39 | 38 / 1 | D | std > pca:16 > std | policy B | var_smoothing=0.01, priors=orig | 39: D | std > pca:16 > std | policy B | var_smoothing=0.001, priors=orig | 0 |
| knn | 12 | 46 | 44 / 2 | D | std > pca:32 > l2 | policy O | k=15, weights=uniform | 46: D | std > pca:32 > l2 | policy O | k=15, weights=distance | 0 |

## Judge 1 (5 classes)

| Family | Settings | Best mistakes | outside pair | Best setting | 2nd best | Fit s per fold |
|---|---:|---:|---:|---|---|---:|
| rf | 1 | 199 | 84 | T | raw | policy A | n=300, max_features=sqrt, leaf=1, class_weight=None | - | 17 |

## Votes and pipelines (stack.py; weights / combiner fitted on inner scores only)

| Kind | Task | Name | Mistakes | outside pair | 20->30 / 30->20 | Members |
|---|---|---|---:|---:|---:|---|
| vote | pair | qda+logreg stack | 15 | 0 | 12 / 3 | qda(D); logreg(D) |
| vote | pair | qda+logreg mean | 15 | 0 | 12 / 3 | qda(D); logreg(D) |
| vote | pair | qda alone (calibrated) | 18 | 0 | 14 / 4 | qda(D) |
