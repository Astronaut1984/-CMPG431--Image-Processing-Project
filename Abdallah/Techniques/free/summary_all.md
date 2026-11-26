# Free search summary (all folds, 164 settings)

## Judge 2 (Speed 20 vs 30, true 20/30 photos)

| Family | Settings | Best mistakes | 20->30 / 30->20 | Best setting | 2nd best | Fit s per fold |
|---|---:|---:|---:|---|---|---:|
| svm | 14 | 57 | 49 / 8 | lefthog+anchor | std > pca:96 | policy A | C=1, gmult=1, class_weight=None | 59: lefthog+anchor | std > pca:64 | policy A | C=1, gmult=0.5, class_weight=None | 0 |
| qda | 13 | 60 | 44 / 16 | lefthog+anchor+ink | std > pca:32 | policy B | reg=0.5, priors=orig | 60: lefthog+anchor+ink | std > pca:32 | policy B | reg=0.3, priors=orig | 0 |
| mlp | 11 | 74 | 48 / 26 | D | std > pca:32 > std | policy A | hidden=[32], alpha=3 | 77: lefthog+anchor | std > pca:32 > std | policy A | hidden=[32], alpha=1 | 1 |
| logreg | 3 | 97 | 45 / 52 | D | std > pca:64 > std | policy A | C=0.3, class_weight=None | 106: D | std > pca:64 > std | policy A | C=10, class_weight=None | 0 |
| hgb | 2 | 98 | 60 / 38 | D | raw | policy A | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=1, iters=300, class_weight=None | 99: D | raw | policy A | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=10, iters=300, class_weight=None | 21 |
| tmpl | 1 | 222 | 208 / 14 | ink | raw | policy O |  | - | 0 |

## Judge 1 (5 classes)

| Family | Settings | Best mistakes | outside pair | Best setting | 2nd best | Fit s per fold |
|---|---:|---:|---:|---|---|---:|
| linsvm | 2 | 602 | 45 | hog | l1blocks:hog > chi2:2 | policy O | C=0.1, class_weight=None | 685 (45): hog | l1blocks:hog > chi2:1 | policy O | C=0.1, class_weight=None | 10 |
| svm | 19 | 276 | 47 | hog | std > pca:128 | policy A | C=10, gmult=1, class_weight=None | 269 (48): hog | std > pca:128 | policy A | C=1, gmult=1, class_weight=None | 1 |
| knn | 19 | 221 | 51 | hog | std > pca:192 > lda | policy O | k=31, weights=distance | 219 (53): hog | std > pca:192 > lda | policy O | k=15, weights=distance | 0 |
| logreg | 12 | 296 | 51 | hog | std | policy A | C=0.001, class_weight=None | 306 (61): hog | std | policy A | C=0.01, class_weight=None | 4 |
| lda | 18 | 233 | 55 | hog | std > pca:384 | policy B | shrinkage=0.3, priors=equal | 226 (56): hog | std > pca:768 | policy B | shrinkage=0.3, priors=equal | 0 |
| mlp | 18 | 354 | 60 | hog | std > pca:64 > std | policy A | hidden=[64], alpha=0.1 | 302 (76): hog | std > pca:128 > std | policy A | hidden=[64], alpha=0.1 | 4 |
| et | 2 | 509 | 74 | hog | raw | policy O | n=400, max_features=sqrt, leaf=1, bootstrap=False, class_weight=None | 383 (104): hog | raw | policy O | n=400, max_features=0.15, leaf=1, bootstrap=False, class_weight=None | 3 |
| hgb | 2 | 309 | 83 | hog | raw | policy O | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=1, iters=300, class_weight=None | 325 (96): hog | raw | policy O | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=1, iters=150, class_weight=None | 59 |
| rf | 2 | 448 | 104 | hog | raw | policy O | n=300, max_features=sqrt, leaf=1, class_weight=None | 429 (128): hog | raw | policy O | n=300, max_features=0.05, leaf=1, class_weight=None | 6 |
| cat | 2 | 345 | 112 | hog | raw | policy O | iters=600, lr=0.07, depth=4, l2=3, borders=64, subsample=0.8, weights=None | 348 (120): hog | raw | policy O | iters=600, lr=0.07, depth=6, l2=3, borders=64, subsample=0.8, weights=None | 12 |
| qda | 12 | 631 | 121 | hog | std > pca:32 | policy B | reg=0.5, priors=orig | 657 (121): hog | std > pca:32 | policy B | reg=0.5, priors=equal | 0 |
| gnb | 12 | 1051 | 273 | hog | std > pca:16 > std | policy B | var_smoothing=1, priors=orig | 1059 (340): hog | std > pca:32 > std | policy B | var_smoothing=1, priors=orig | 0 |

## Votes and pipelines (stack.py; weights / combiner fitted on inner scores only)

| Kind | Task | Name | Mistakes | outside pair | 20->30 / 30->20 | Members |
|---|---|---|---:|---:|---:|---|
| pipe | full | F1 S+K+L+M mean (= v1) | 87 | 37 | 29 / 21 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = vote svm+knn+lda+mlp mean | 87 | 37 | 29 / 21 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | v1 svm+knn+lda+mlp mean (primary) | 87 | 37 | 29 / 21 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | v5 four mean, no judge-1 input | 88 | 37 | 38 / 13 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | F2 S+K+L+M mean, no judge-1 input (= v5) | 88 | 37 | 38 / 13 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | F6 S'+K'+L+M'+H mean | 89 | 36 | 29 / 24 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | F4 S+K+L+M+H mean, no judge-1 input | 89 | 38 | 38 / 13 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | F3 S+K+L+M+H mean | 89 | 38 | 29 / 22 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | v6 svm+lda mean, no judge-1 input | 91 | 40 | 38 / 13 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = vote svm+knn+lda+mlp stack | 92 | 42 | 29 / 21 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = vote svm+knn stack | 92 | 43 | 29 / 20 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = vote svm+knn+lda stack | 92 | 42 | 29 / 21 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | v3 svm+knn+lda mean | 92 | 41 | 29 / 22 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | v4 svm+knn+lda+mlp stack | 92 | 42 | 29 / 21 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = vote svm+knn+lda mean | 92 | 41 | 29 / 22 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | v2 svm+lda mean | 93 | 40 | 30 / 23 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = vote svm+lda mean | 93 | 40 | 30 / 23 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | F5 S'+K'+L+M' mean | 93 | 41 | 29 / 23 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | r4 svm pca:96 C1 g0.5 | 94 | 50 | 30 / 14 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = linsvm chi2:2 C0.1 O | 95 | 45 | 36 / 14 | linsvm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = vote svm+lda stack | 95 | 41 | 30 / 24 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = linsvm chi2:1 C0.1 O | 95 | 45 | 35 / 15 | linsvm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | round-3 best per family: svm LA P96 + qda LA+ink + mlpD + templates | 96 | 50 | 31 / 15 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = svm hog std > pca:128 A {'C': 10, 'gmult': 1, 'class_weight': None} | 96 | 47 | 33 / 16 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = svm hog std > pca:192 A {'C': 0.3, 'gmult': 0.3, 'class_weight': None} | 96 | 51 | 32 / 13 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = svm hog std > pca:192 A {'C': 100, 'gmult': 1, 'class_weight': None} | 96 | 50 | 31 / 15 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = svm hog std > pca:192 A {'C': 1, 'gmult': 0.3, 'class_weight': None} | 96 | 52 | 30 / 14 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = svm hog std > pca:192 A {'C': 10, 'gmult': 1, 'class_weight': 'balanced'} | 96 | 50 | 31 / 15 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | r4 svm pca:128 C1 g1 | 96 | 50 | 31 / 15 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | r4 qda pca:48 reg0.5 | 97 | 50 | 34 / 13 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = vote svm+knn mean | 98 | 49 | 29 / 20 | vote(); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | r4 qda pca:32 reg0.3 | 98 | 50 | 31 / 17 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | r4 svm pca:96 C0.3 g1 | 98 | 50 | 31 / 17 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | r4 qda pca:32 reg0.7 | 99 | 50 | 34 / 15 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = logreg Z A C0.001 (information only) | 99 | 51 | 33 / 15 | logreg(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | three specialists: svmLA + qdaLA + mlpD + templates | 99 | 50 | 35 / 14 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = knn hog std > pca:384 > lda O {'k': 7, 'weights': 'distance'} | 99 | 54 | 30 / 15 | knn(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = knn hog std > pca:192 > lda O {'k': 31, 'weights': 'distance'} | 99 | 51 | 33 / 15 | knn(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | combiner C=0.1 | 100 | 50 | 41 / 9 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | combiner without judge 1's pair input | 101 | 50 | 38 / 13 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = knn hog std > pca:192 > lda O {'k': 15, 'weights': 'uniform'} | 101 | 53 | 33 / 15 | knn(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = knn hog std > pca:192 > lda O {'k': 15, 'weights': 'distance'} | 101 | 53 | 33 / 15 | knn(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | svmLA replacement: svmLA + templates | 102 | 50 | 40 / 12 | svm(hog); svm(lefthog+anchor); tmpl(ink) |
| pipe | full | three specialists: svmLA + qdaLA + mlpD + templates (mean) | 104 | 50 | 51 / 3 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor); mlp(D); tmpl(ink) |
| pipe | full | combiner C=10 | 104 | 50 | 30 / 24 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | round-3 best per family: svm LA P96 + qda LA+ink + mlpD + templates (mean) | 106 | 50 | 52 / 4 | svm(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = lda hog std > pca:384 B {'shrinkage': 0.3, 'priors': 'equal'} | 107 | 55 | 30 / 22 | lda(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | F reference: svmF + templates | 107 | 50 | 45 / 12 | svm(hog); svm(D); tmpl(ink) |
| pipe | full | judge 1 = mlp hog std > pca:64 > std A {'hidden': [64], 'alpha': 0.1} | 110 | 60 | 33 / 17 | mlp(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = logreg Z A C0.01 (information only) | 111 | 61 | 33 / 17 | logreg(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = lda hog std > pca:384 B {'shrinkage': 'auto', 'priors': 'equal'} | 112 | 57 | 30 / 25 | lda(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = et hog raw O {'n': 400, 'max_features': 'sqrt', 'leaf': 1, 'bootstrap': False, 'class_weight': None} | 123 | 74 | 37 / 12 | et(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = mlp hog std > pca:128 > std A {'hidden': [64], 'alpha': 0.1} | 125 | 76 | 33 / 16 | mlp(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = logreg hog std > pca:384 > std A {'C': 0.003, 'class_weight': None} | 130 | 82 | 33 / 15 | logreg(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = mlp hog std > pca:128 > std A {'hidden': [128], 'alpha': 1} | 130 | 81 | 35 / 14 | mlp(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = hgb hog raw O {'lr': 0.08, 'bins': 63, 'min_leaf': 20, 'leaves': 15, 'l2': 1, 'iters': 300, 'class_weight': None} | 132 | 83 | 34 / 15 | hgb(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = logreg hog std > pca:384 > std A {'C': 0.001, 'class_weight': None} | 133 | 87 | 33 / 13 | logreg(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = logreg hog std > pca:384 > std A {'C': 0.01, 'class_weight': None} | 137 | 87 | 33 / 17 | logreg(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = hgb hog raw O {'lr': 0.08, 'bins': 63, 'min_leaf': 20, 'leaves': 15, 'l2': 1, 'iters': 150, 'class_weight': None} | 145 | 96 | 33 / 16 | hgb(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = et hog raw O {'n': 400, 'max_features': 0.15, 'leaf': 1, 'bootstrap': False, 'class_weight': None} | 152 | 104 | 35 / 13 | et(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = rf hog raw O {'n': 300, 'max_features': 'sqrt', 'leaf': 1, 'class_weight': None} | 152 | 104 | 36 / 12 | rf(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = cat hog raw O {'iters': 600, 'lr': 0.07, 'depth': 4, 'l2': 3, 'borders': 64, 'subsample': 0.8, 'weights': None} | 160 | 112 | 33 / 15 | cat(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 = cat hog raw O {'iters': 600, 'lr': 0.07, 'depth': 6, 'l2': 3, 'borders': 64, 'subsample': 0.8, 'weights': None} | 169 | 120 | 33 / 16 | cat(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | shipped-like: digit SVM | 174 | 50 | 75 / 49 | svm(hog); svm(digit) |
| pipe | full | judge 1 = rf hog raw O {'n': 300, 'max_features': 0.05, 'leaf': 1, 'class_weight': None} | 177 | 128 | 36 / 13 | rf(hog); svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D); tmpl(ink) |
| pipe | full | judge 1 alone | 271 | 50 | 203 / 18 | svm(hog) |
| vote | pair | svmLA+qdaLA+mlp mean | 50 | 0 | 45 / 5 | svm(lefthog+anchor); qda(lefthog+anchor); mlp(D) |
| vote | pair | round-3 best three mean | 52 | 0 | 47 / 5 | svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D) |
| vote | pair | svmLA+qdaLA+mlp+svmF+qdaD stack | 55 | 0 | 46 / 9 | svm(lefthog+anchor); qda(lefthog+anchor); mlp(D); svm(D); qda(D) |
| vote | pair | round-3 best three stack | 55 | 0 | 47 / 8 | svm(lefthog+anchor); qda(lefthog+anchor+ink); mlp(D) |
| vote | pair | svmLA+qdaLA+mlp stack | 55 | 0 | 47 / 8 | svm(lefthog+anchor); qda(lefthog+anchor); mlp(D) |
| vote | pair | svmLA+qdaLA+mlp+svmF+qdaD mean | 55 | 0 | 47 / 8 | svm(lefthog+anchor); qda(lefthog+anchor); mlp(D); svm(D); qda(D) |
| vote | pair | svmLA+qdaLA+svmF mean | 56 | 0 | 49 / 7 | svm(lefthog+anchor); qda(lefthog+anchor); svm(D) |
| vote | pair | qdaLA+mlp stack | 56 | 0 | 48 / 8 | qda(lefthog+anchor); mlp(D) |
| vote | pair | qdaLA+mlp mean | 57 | 0 | 47 / 10 | qda(lefthog+anchor); mlp(D) |
| vote | pair | svmLA+qdaLA+svmF stack | 58 | 0 | 49 / 9 | svm(lefthog+anchor); qda(lefthog+anchor); svm(D) |
| vote | pair | svmLA+qdaLA mean | 59 | 0 | 47 / 12 | svm(lefthog+anchor); qda(lefthog+anchor) |
| vote | pair | svmLA+qdaLA stack | 60 | 0 | 50 / 10 | svm(lefthog+anchor); qda(lefthog+anchor) |
| vote | pair | svmLA+svmF mean | 64 | 0 | 53 / 11 | svm(lefthog+anchor); svm(D) |
| vote | pair | svmLA+mlp mean | 66 | 0 | 56 / 10 | svm(lefthog+anchor); mlp(D) |
| vote | pair | svmLA+svmF stack | 70 | 0 | 63 / 7 | svm(lefthog+anchor); svm(D) |
| vote | pair | svmLA+mlp stack | 72 | 0 | 65 / 7 | svm(lefthog+anchor); mlp(D) |
| vote | s1 | judge-1 svm+knn+lda mean | 190 | 41 | 126 / 23 | svm(hog); knn(hog); lda(hog) |
| vote | s1 | judge-1 svm+knn+lda+mlp mean | 190 | 37 | 121 / 32 | svm(hog); knn(hog); lda(hog); mlp(hog) |
| vote | s1 | judge-1 svm+knn stack | 223 | 43 | 111 / 69 | svm(hog); knn(hog) |
| vote | s1 | judge-1 svm+knn mean | 236 | 49 | 177 / 10 | svm(hog); knn(hog) |
| vote | s1 | judge-1 svm+knn+lda+mlp stack | 241 | 42 | 94 / 105 | svm(hog); knn(hog); lda(hog); mlp(hog) |
| vote | s1 | judge-1 svm+knn+lda stack | 242 | 42 | 87 / 113 | svm(hog); knn(hog); lda(hog) |
| vote | s1 | judge-1 svm+lda mean | 245 | 40 | 178 / 27 | svm(hog); lda(hog) |
| vote | s1 | judge-1 svm+lda stack | 246 | 41 | 79 / 126 | svm(hog); lda(hog) |
