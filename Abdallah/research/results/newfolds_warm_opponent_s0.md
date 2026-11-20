# Warm opponent colour map

1 frozen shuffle(s), 5 folds each, 185 signs and 5,550 photos. Evaluation via `research/baseline_newfolds.py`.

| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |
|---|---:|---:|---:|---|---:|---:|
| 0 | 99.50% | 0.9949 | 28 | 99.4% / 99.6% / 99.4% / 99.5% / 99.6% | 0.10% | 90.7% |

**Recall per class** (share of each sign recognised)

| Shuffle | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| 0 | 90.7% | 99.4% | 99.9% | 99.9% | 100.0% |

**Accuracy by damage label** (labels: research/results/defect_labels_check.md)

| Label | Photos | shuffle 0 |
|---|---:|---:|
| covered | 1817 | 99.28% |
| glare | 1218 | 99.34% |
| streaks | 800 | 99.62% |
| dark | 1032 | 99.81% |
| washed | 283 | 97.88% |
| blurry | 200 | 99.50% |
| small | 1052 | 98.19% |
| clean | 1295 | 99.77% |
