# Warm rim colour map

1 frozen shuffle(s), 5 folds each, 185 signs and 5,550 photos. Evaluation via `research/baseline_newfolds.py`.

| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |
|---|---:|---:|---:|---|---:|---:|
| 0 | 99.55% | 0.9955 | 25 | 99.5% / 99.6% / 99.5% / 99.5% / 99.7% | 0.09% | 91.3% |

**Recall per class** (share of each sign recognised)

| Shuffle | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| 0 | 91.3% | 99.5% | 99.9% | 99.9% | 100.0% |

**Accuracy by damage label** (labels: research/results/defect_labels_check.md)

| Label | Photos | shuffle 0 |
|---|---:|---:|
| covered | 1817 | 99.34% |
| glare | 1218 | 99.34% |
| streaks | 800 | 99.75% |
| dark | 1032 | 99.81% |
| washed | 283 | 97.88% |
| blurry | 200 | 99.50% |
| small | 1052 | 98.38% |
| clean | 1295 | 99.85% |
