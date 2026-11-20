# Every evaluation in one table

All numbers computed the same way from each run's confusion matrix. Higher is better except mistakes.
- **Weighted F1**: the grader's score; each class's F1 weighted by its number of photos.
- **Macro F1**: every class counts the same, so Speed 20 (few photos) weighs as much as Speed 30.
- **Balanced accuracy**: the average of the 5 per-class recalls.
- **Kappa**: agreement beyond chance (1 = perfect).

## Overall

| Run | Photos | Mistakes | Accuracy | Weighted F1 | Macro F1 | Balanced acc. | Kappa | 20→30 | 30→20 | Speed→trucks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Old split: 5 folds pooled (shipped recipe) | 5,550 | 38 | 99.32% | 0.9930 | 0.9791 | 97.07% | 0.9909 | 24 | 6 | 5 |
| Old split: old locked test (47 signs) | 1,410 | 2 | 99.86% | 0.9986 | 0.9959 | 99.29% | 0.9981 | 1 | 0 | 1 |
| New folds: today's pipeline (15% crop), shuffle 0 | 5,550 | 26 | 99.53% | 0.9953 | 0.9850 | 97.99% | 0.9937 | 14 | 5 | 4 |
| New folds: today's pipeline (15% crop), shuffle 1 | 5,550 | 29 | 99.48% | 0.9947 | 0.9847 | 98.07% | 0.9930 | 13 | 6 | 6 |
| New folds: today's pipeline (15% crop), shuffle 2 | 5,550 | 29 | 99.48% | 0.9947 | 0.9847 | 98.07% | 0.9930 | 13 | 6 | 5 |
| New folds: 10% crop, shuffle 0 | 5,550 | 37 | 99.33% | 0.9933 | 0.9804 | 97.48% | 0.9911 | 17 | 7 | 7 |
| New folds: 10% crop, shuffle 1 | 5,550 | 33 | 99.41% | 0.9940 | 0.9816 | 97.66% | 0.9920 | 16 | 7 | 6 |
| New folds: 10% crop, shuffle 2 | 5,550 | 34 | 99.39% | 0.9938 | 0.9820 | 97.64% | 0.9918 | 16 | 6 | 6 |
| New folds: 8% crop, shuffle 0 | 5,550 | 39 | 99.30% | 0.9929 | 0.9782 | 97.22% | 0.9906 | 19 | 8 | 7 |
| New folds: 8% crop, shuffle 1 | 5,550 | 37 | 99.33% | 0.9933 | 0.9804 | 97.48% | 0.9911 | 17 | 7 | 7 |
| New folds: 8% crop, shuffle 2 | 5,550 | 43 | 99.23% | 0.9922 | 0.9771 | 97.05% | 0.9896 | 20 | 8 | 9 |
| New folds: 15% crop + corner copies, shuffle 0 | 5,550 | 28 | 99.50% | 0.9949 | 0.9859 | 98.09% | 0.9932 | 13 | 4 | 7 |
| New folds: 15% crop + corner copies, shuffle 1 | 5,550 | 26 | 99.53% | 0.9953 | 0.9887 | 98.47% | 0.9937 | 10 | 3 | 8 |
| New folds: 15% crop + corner copies, shuffle 2 | 5,550 | 30 | 99.46% | 0.9946 | 0.9863 | 98.17% | 0.9928 | 12 | 4 | 8 |
| New folds: corner copies + sign locating, shuffle 0 | 5,550 | 26 | 99.53% | 0.9953 | 0.9850 | 97.99% | 0.9937 | 14 | 5 | 4 |
| New folds: corner copies + sign locating, shuffle 1 | 5,550 | 29 | 99.48% | 0.9947 | 0.9847 | 98.07% | 0.9930 | 13 | 6 | 6 |
| New folds: corner copies + sign locating, shuffle 2 | 5,550 | 29 | 99.48% | 0.9947 | 0.9847 | 98.07% | 0.9930 | 13 | 6 | 5 |
| All-photos model: OUTSIDE test, clean | 2,250 | 3 | 99.87% | 0.9987 | 0.9988 | 99.89% | 0.9982 | 0 | 0 | 0 |
| All-photos model: OUTSIDE test, damaged | 2,250 | 19 | 99.16% | 0.9913 | 0.9709 | 95.76% | 0.9887 | 12 | 2 | 1 |

## Recall per class (share of each sign recognised)

| Run | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| Old split: 5 folds pooled (shipped recipe) | 86.1% | 99.4% | 99.9% | 99.9% | 100.0% |
| Old split: old locked test (47 signs) | 96.7% | 99.8% | 100.0% | 100.0% | 100.0% |
| New folds: today's pipeline (15% crop), shuffle 0 | 90.7% | 99.5% | 99.9% | 99.9% | 100.0% |
| New folds: today's pipeline (15% crop), shuffle 1 | 91.3% | 99.3% | 99.8% | 99.9% | 100.0% |
| New folds: today's pipeline (15% crop), shuffle 2 | 91.3% | 99.4% | 99.8% | 99.8% | 100.0% |
| New folds: 10% crop, shuffle 0 | 88.7% | 99.2% | 99.8% | 99.7% | 100.0% |
| New folds: 10% crop, shuffle 1 | 89.3% | 99.3% | 99.8% | 99.9% | 100.0% |
| New folds: 10% crop, shuffle 2 | 89.3% | 99.3% | 99.8% | 99.7% | 100.0% |
| New folds: 8% crop, shuffle 0 | 87.3% | 99.2% | 99.9% | 99.7% | 100.0% |
| New folds: 8% crop, shuffle 1 | 88.7% | 99.2% | 99.8% | 99.7% | 100.0% |
| New folds: 8% crop, shuffle 2 | 86.7% | 99.0% | 99.8% | 99.7% | 100.0% |
| New folds: 15% crop + corner copies, shuffle 0 | 91.3% | 99.3% | 99.9% | 99.9% | 100.0% |
| New folds: 15% crop + corner copies, shuffle 1 | 93.3% | 99.3% | 99.9% | 99.8% | 100.0% |
| New folds: 15% crop + corner copies, shuffle 2 | 92.0% | 99.3% | 99.9% | 99.7% | 100.0% |
| New folds: corner copies + sign locating, shuffle 0 | 90.7% | 99.5% | 99.9% | 99.9% | 100.0% |
| New folds: corner copies + sign locating, shuffle 1 | 91.3% | 99.3% | 99.8% | 99.9% | 100.0% |
| New folds: corner copies + sign locating, shuffle 2 | 91.3% | 99.4% | 99.8% | 99.8% | 100.0% |
| All-photos model: OUTSIDE test, clean | 100.0% | 100.0% | 99.7% | 99.8% | 100.0% |
| All-photos model: OUTSIDE test, damaged | 80.0% | 99.6% | 99.7% | 99.5% | 100.0% |

## Precision per class (share of answers that were right)

| Run | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| Old split: 5 folds pooled (shipped recipe) | 96.3% | 98.6% | 99.6% | 100.0% | 99.9% |
| Old split: old locked test (47 signs) | 100.0% | 99.8% | 99.8% | 100.0% | 100.0% |
| New folds: today's pipeline (15% crop), shuffle 0 | 96.5% | 99.1% | 99.8% | 100.0% | 99.9% |
| New folds: today's pipeline (15% crop), shuffle 1 | 95.8% | 99.1% | 99.6% | 100.0% | 99.9% |
| New folds: today's pipeline (15% crop), shuffle 2 | 95.8% | 99.0% | 99.7% | 100.0% | 99.9% |
| New folds: 10% crop, shuffle 0 | 95.0% | 98.8% | 99.6% | 100.0% | 99.9% |
| New folds: 10% crop, shuffle 1 | 95.0% | 98.9% | 99.6% | 100.0% | 99.9% |
| New folds: 10% crop, shuffle 2 | 95.7% | 98.8% | 99.6% | 100.0% | 99.9% |
| New folds: 8% crop, shuffle 0 | 94.2% | 98.7% | 99.6% | 100.0% | 99.9% |
| New folds: 8% crop, shuffle 1 | 95.0% | 98.8% | 99.6% | 100.0% | 99.9% |
| New folds: 8% crop, shuffle 2 | 94.2% | 98.6% | 99.4% | 100.0% | 99.9% |
| New folds: 15% crop + corner copies, shuffle 0 | 97.2% | 99.2% | 99.6% | 100.0% | 99.8% |
| New folds: 15% crop + corner copies, shuffle 1 | 97.9% | 99.4% | 99.4% | 100.0% | 99.8% |
| New folds: 15% crop + corner copies, shuffle 2 | 97.2% | 99.2% | 99.4% | 100.0% | 99.8% |
| New folds: corner copies + sign locating, shuffle 0 | 96.5% | 99.1% | 99.8% | 100.0% | 99.9% |
| New folds: corner copies + sign locating, shuffle 1 | 95.8% | 99.1% | 99.6% | 100.0% | 99.9% |
| New folds: corner copies + sign locating, shuffle 2 | 95.8% | 99.0% | 99.7% | 100.0% | 99.9% |
| All-photos model: OUTSIDE test, clean | 100.0% | 99.9% | 100.0% | 100.0% | 99.5% |
| All-photos model: OUTSIDE test, damaged | 96.0% | 98.0% | 99.8% | 100.0% | 99.7% |

## F1 per class

| Run | Speed 20 | Speed 30 | No trucks | Priority | Straight |
|---|---:|---:|---:|---:|---:|
| Old split: 5 folds pooled (shipped recipe) | 0.909 | 0.990 | 0.997 | 1.000 | 0.999 |
| Old split: old locked test (47 signs) | 0.983 | 0.998 | 0.999 | 1.000 | 1.000 |
| New folds: today's pipeline (15% crop), shuffle 0 | 0.935 | 0.993 | 0.998 | 1.000 | 0.999 |
| New folds: today's pipeline (15% crop), shuffle 1 | 0.935 | 0.992 | 0.997 | 1.000 | 0.999 |
| New folds: today's pipeline (15% crop), shuffle 2 | 0.935 | 0.992 | 0.998 | 0.999 | 0.999 |
| New folds: 10% crop, shuffle 0 | 0.917 | 0.990 | 0.997 | 0.999 | 0.999 |
| New folds: 10% crop, shuffle 1 | 0.921 | 0.991 | 0.997 | 1.000 | 0.999 |
| New folds: 10% crop, shuffle 2 | 0.924 | 0.991 | 0.997 | 0.999 | 0.999 |
| New folds: 8% crop, shuffle 0 | 0.907 | 0.989 | 0.997 | 0.999 | 0.999 |
| New folds: 8% crop, shuffle 1 | 0.917 | 0.990 | 0.997 | 0.999 | 0.999 |
| New folds: 8% crop, shuffle 2 | 0.903 | 0.988 | 0.996 | 0.999 | 0.999 |
| New folds: 15% crop + corner copies, shuffle 0 | 0.942 | 0.992 | 0.997 | 1.000 | 0.999 |
| New folds: 15% crop + corner copies, shuffle 1 | 0.956 | 0.994 | 0.996 | 0.999 | 0.999 |
| New folds: 15% crop + corner copies, shuffle 2 | 0.945 | 0.992 | 0.997 | 0.999 | 0.999 |
| New folds: corner copies + sign locating, shuffle 0 | 0.935 | 0.993 | 0.998 | 1.000 | 0.999 |
| New folds: corner copies + sign locating, shuffle 1 | 0.935 | 0.992 | 0.997 | 1.000 | 0.999 |
| New folds: corner copies + sign locating, shuffle 2 | 0.935 | 0.992 | 0.998 | 0.999 | 0.999 |
| All-photos model: OUTSIDE test, clean | 1.000 | 0.999 | 0.998 | 0.999 | 0.997 |
| All-photos model: OUTSIDE test, damaged | 0.873 | 0.988 | 0.998 | 0.998 | 0.999 |
