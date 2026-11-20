# Warm rim colour map

3 frozen shuffle(s), 5 folds each, 185 signs and 5,550 photos. Evaluation via `research/baseline_newfolds.py`.

| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |
|---|---:|---:|---:|---|---:|---:|
| 0 | 99.55% | 0.9955 | 25 | 99.5% / 99.6% / 99.5% / 99.5% / 99.7% | 0.09% | 91.3% |
| 1 | 99.42% | 0.9942 | 32 | 99.4% / 99.0% / 99.5% / 99.5% / 99.7% | 0.23% | 90.0% |
| 2 | 99.44% | 0.9944 | 31 | 99.9% / 99.6% / 99.5% / 99.5% / 98.7% | 0.41% | 90.0% |

**Recall per class** (share of each sign recognised)

| Shuffle | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| 0 | 91.3% | 99.5% | 99.9% | 99.9% | 100.0% |
| 1 | 90.0% | 99.3% | 99.8% | 99.9% | 100.0% |
| 2 | 90.0% | 99.4% | 99.8% | 99.8% | 100.0% |

**Accuracy by damage label** (labels: research/results/defect_labels_check.md)

| Label | Photos | shuffle 0 | shuffle 1 | shuffle 2 |
|---|---:|---:|---:|---:|
| covered | 1817 | 99.34% | 99.12% | 99.17% |
| glare | 1218 | 99.34% | 99.34% | 99.34% |
| streaks | 800 | 99.75% | 99.38% | 99.25% |
| dark | 1032 | 99.81% | 99.61% | 99.71% |
| washed | 283 | 97.88% | 97.88% | 98.23% |
| blurry | 200 | 99.50% | 100.00% | 99.50% |
| small | 1052 | 98.38% | 98.10% | 98.19% |
| clean | 1295 | 99.85% | 99.77% | 99.77% |
