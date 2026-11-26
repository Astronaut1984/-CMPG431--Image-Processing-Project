# Every pair setting (all folds): mistakes [20->30/30->20]

## hgb
- 98 [60/38] D | raw | policy A | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=1, iters=300, class_weight=None (21s/fit)
- 99 [62/37] D | raw | policy A | lr=0.08, bins=63, min_leaf=20, leaves=15, l2=10, iters=300, class_weight=None (21s/fit)

## logreg
- 97 [45/52] D | std > pca:64 > std | policy A | C=0.3, class_weight=None (0s/fit)
- 106 [40/66] D | std > pca:64 > std | policy A | C=10, class_weight=None (0s/fit)
- 109 [42/67] D | std > pca:64 > std | policy A | C=3, class_weight=None (0s/fit)

## mlp
- 74 [48/26] D | std > pca:32 > std | policy A | hidden=[32], alpha=3 (1s/fit)
- 77 [41/36] lefthog+anchor | std > pca:32 > std | policy A | hidden=[32], alpha=1 (1s/fit)
- 83 [43/40] D | std > pca:32 > std | policy A | hidden=[64], alpha=1 (1s/fit)
- 84 [58/26] lefthog+anchor | std > pca:32 > std | policy A | hidden=[32], alpha=3 (1s/fit)
- 84 [71/13] lefthog+anchor | std > pca:64 > std | policy A | hidden=[32], alpha=3 (1s/fit)
- 86 [58/28] lefthog+anchor+struct | std > pca:32 > std | policy A | hidden=[32], alpha=3 (1s/fit)
- 86 [44/42] D | std > pca:32 > std | policy A | hidden=[32], alpha=1 (1s/fit)
- 86 [57/29] lefthog+anchor | std > pca:32 > std | policy A | hidden=[64], alpha=3 (1s/fit)
- 88 [59/29] lefthog+anchor+ink | std > pca:32 > std | policy A | hidden=[32], alpha=3 (1s/fit)
- 119 [114/5] lefthog+anchor | std > pca:32 > std | policy A | hidden=[32], alpha=10 (1s/fit)
- 127 [77/50] anchor | std > pca:32 > std | policy A | hidden=[32], alpha=3 (1s/fit)

## qda
- 60 [44/16] lefthog+anchor+ink | std > pca:32 | policy B | reg=0.5, priors=orig (0s/fit)
- 60 [42/18] lefthog+anchor+ink | std > pca:32 | policy B | reg=0.3, priors=orig (0s/fit)
- 61 [46/15] lefthog+anchor+ink | std > pca:32 | policy B | reg=0.7, priors=orig (0s/fit)
- 66 [50/16] lefthog+anchor+struct | std > pca:32 | policy B | reg=0.5, priors=orig (0s/fit)
- 68 [49/19] lefthog+anchor | std > pca:32 | policy B | reg=0.7, priors=orig (0s/fit)
- 68 [49/19] lefthog+anchor | std > pca:32 | policy B | reg=0.5, priors=orig (0s/fit)
- 69 [47/22] lefthog+anchor | std > pca:32 | policy B | reg=0.3, priors=orig (0s/fit)
- 70 [60/10] lefthog+anchor | std > pca:48 | policy B | reg=0.5, priors=orig (0s/fit)
- 70 [61/9] lefthog+anchor+ink | std > pca:48 | policy B | reg=0.5, priors=orig (0s/fit)
- 79 [56/23] D | std > pca:32 | policy B | reg=0.5, priors=orig (0s/fit)
- 80 [59/21] D | std > pca:32 | policy B | reg=0.9, priors=equal (0s/fit)
- 89 [62/27] anchor | std > pca:32 | policy B | reg=0.5, priors=orig (0s/fit)
- 97 [42/55] lefthog+anchor | std > pca:16 | policy B | reg=0.5, priors=orig (0s/fit)

## svm
- 57 [49/8] lefthog+anchor | std > pca:96 | policy A | C=1, gmult=1, class_weight=None (0s/fit)
- 59 [47/12] lefthog+anchor | std > pca:64 | policy A | C=1, gmult=0.5, class_weight=None (0s/fit)
- 60 [49/11] lefthog+anchor | std > pca:96 | policy A | C=1, gmult=0.5, class_weight=None (0s/fit)
- 60 [49/11] lefthog+anchor | std > pca:128 | policy A | C=1, gmult=1, class_weight=None (0s/fit)
- 64 [50/14] lefthog+anchor+ink | std > pca:64 | policy A | C=1, gmult=1, class_weight=None (0s/fit)
- 65 [58/7] lefthog+anchor | std > pca:96 | policy A | C=0.3, gmult=1, class_weight=None (0s/fit)
- 65 [51/14] lefthog+anchor | std > pca:64 | policy A | C=1, gmult=1, class_weight=None (0s/fit)
- 67 [50/17] lefthog+anchor+struct | std > pca:64 | policy A | C=1, gmult=1, class_weight=None (0s/fit)
- 70 [48/22] lefthog+anchor | std > pca:64 | policy A | C=3, gmult=1, class_weight=None (0s/fit)
- 72 [60/12] D | std > pca:192 | policy A | C=10, gmult=2, class_weight=balanced (1s/fit)
- 74 [46/28] lefthog+anchor | std > pca:32 | policy A | C=1, gmult=1, class_weight=None (0s/fit)
- 76 [59/17] anchor | std > pca:64 | policy A | C=1, gmult=1, class_weight=None (0s/fit)
- 76 [51/25] D | std > pca:64 | policy A | C=1, gmult=1, class_weight=None (0s/fit)
- 122 [74/48] digit | std > pca:192 | policy A | C=10, gmult=1, class_weight=balanced (1s/fit)

## tmpl
- 222 [208/14] ink | raw | policy O |  (0s/fit)
