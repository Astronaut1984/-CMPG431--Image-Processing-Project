# Yellow and orange rims and the Speed 20/30 decision

## Decision

- **Colour cue — none.** The milder map made **25 / 32 / 31** mistakes versus **26 / 29 / 29**. The listed rim tracks had **5 / 4 / 5** versus **5 / 2 / 3**. The stronger map made **28** mistakes on shuffle 0 versus **26**.
- **Speed 20/30 — adopt the zero-aligned referee.** It made **19 / 23 / 22** mistakes versus **26 / 29 / 29**. Speed 20 recall rose to **94.0% / 93.3% / 94.0%**.
- [Exact adoption patch](adopt_digit_anchor.patch) and [scored research module](../../exp_digit_anchor.py). The patch wires the added score into training and raw-image prediction. It applies cleanly and matches the scored module in a synthetic feature, fit, and serialization check.

## Full five-class scores

- Each shuffle holds out physical signs in five folds. It scores the same 5,550 photos from 185 signs.
- Adoption required strictly fewer total mistakes on every shuffle. For colour, the listed rim tracks also had to improve across the three shuffles.
- The five named rim tracks account for 150 fold photos, 30 per track. The counts use those exact track IDs, including 1_00024.

| Run | Shuffle | Mistakes | Listed rim mistakes | Weighted F1 | Macro F1 | Speed 20 recall | 20→30 | 30→20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0 | 26 | 5 | 0.99527 | 0.98496 | 90.7% | 14 | 5 |
| Baseline | 1 | 29 | 2 | 0.99474 | 0.98470 | 91.3% | 13 | 6 |
| Baseline | 2 | 29 | 3 | 0.99474 | 0.98466 | 91.3% | 13 | 6 |
| Milder warm map, screen | 0 | 25 | 5 | 0.99546 | 0.98575 | 91.3% | 13 | 5 |
| Stronger warm map, screen | 0 | 28 | 5 | 0.99491 | 0.98357 | 90.7% | 14 | 7 |
| Milder warm map, confirmation | 0 | 25 | 5 | 0.99546 | 0.98575 | 91.3% | 13 | 5 |
| Milder warm map, confirmation | 1 | 32 | 4 | 0.99418 | 0.98243 | 90.0% | 15 | 7 |
| Milder warm map, confirmation | 2 | 31 | 5 | 0.99436 | 0.98309 | 90.0% | 15 | 6 |
| Zero-aligned referee | 0 | 19 | 3 | 0.99656 | 0.98966 | 94.0% | 9 | 3 |
| Zero-aligned referee | 1 | 23 | 3 | 0.99583 | 0.98854 | 93.3% | 10 | 3 |
| Zero-aligned referee | 2 | 22 | 3 | 0.99602 | 0.98927 | 94.0% | 9 | 3 |

## Colour maps

- The milder map adds a yellow signal when red and green are both stronger than blue.
- The stronger map also boosts orange by measuring red against blue and tapering the signal toward green.
- Both preserve the existing red response. They divide by brightness, suppress small colour differences, and give zero for equal-channel grey and white.
- Each map was used in the whole-sign HOG and tested in the ring finder. The locator gate fired on **0 of 5,550** fold photos with each map. The average Straight crop stayed dark.
- [Milder map sheet](warm_map.png) · [Stronger map sheet](opponent_map.png). Each row shows the same crop with the old and candidate map on a common brightness scale.

| Group | Old redness | Milder map | Stronger map |
| --- | ---: | ---: | ---: |
| 0_00005 | 67.4 | 68.1 | 75.4 |
| 1_00024 | 64.8 | 65.2 | 68.5 |
| 1_00036 | 75.1 | 77.8 | 86.0 |
| 1_00069 | 39.4 | 41.5 | 48.7 |
| 1_00073 | 39.0 | 45.7 | 49.7 |
| Straight crop | 3.8 | 4.4 | 4.8 |

Values are mean pixel responses on a 0–255 scale. The rim rows use the same annulus for each map, estimated by the old ring finder on each fold photo.

## Speed 20/30 screens

- The cheap screens use shuffle 0 and 1,920 true Speed 20/30 photos. Their control is the original digit specialist, run by itself.
- The aligned specialist finds the shared zero with an oval template and uses it to frame the left digit. It reads edges, a thumbnail and ink profiles, with a fixed window when the zero match is weak.
- The full candidate gave the referee three scores from the first judge, the original specialist and the aligned specialist. The referee learned from inner folds that held out whole signs.
- Staff-like damage added 2,130 small copies from clearer training frames, with polygons, glare or rain. It increased Speed 30 mistakes and stopped at screening.
- Shifted ink templates ignored the two worst-matching tiles. Their blend improved the screen. The aligned blend made fewer mistakes and retained more Speed 20s, so it advanced.

| Shuffle 0, pair only | Mistakes | Weighted F1 | Macro F1 | Speed 20 recall | 20→30 | 30→20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original specialist | 22 | 0.98854 | 0.96023 | 92.7% | 11 | 11 |
| Aligned specialist | 18 | 0.99054 | 0.96685 | 92.0% | 12 | 6 |
| Original plus aligned, equal blend | 12 | 0.99367 | 0.97776 | 93.3% | 10 | 2 |
| Staff-like damage | 26 | 0.98654 | 0.95356 | 92.7% | 11 | 15 |
| Shifted ink templates | 40 | 0.97793 | 0.91922 | 75.3% | 37 | 3 |
| Original plus templates, blend | 15 | 0.99202 | 0.97176 | 90.7% | 14 | 1 |

## Files and verification

- [Zero-aligned run JSON](../newfolds_digit_anchor.json) · [run report](../newfolds_digit_anchor.md).
- [Milder warm map run JSON](../newfolds_warm_rim.json) · [run report](../newfolds_warm_rim.md).
- [Milder screen](../newfolds_warm_rim_s0.json) · [Stronger screen](../newfolds_warm_opponent_s0.json).
- [Alignment screen](digit_anchor_pair_s0.json) · [Damage screen](digit_damage_pair_s0.json) · [Template screen](digit_templates_pair_s0.json).
- Active experiment time was **32 min 51 s** across screens, confirmations and locator checks. Runs used Python 3.13 with PYTHONDONTWRITEBYTECODE=1, OPENBLAS_NUM_THREADS=4, OMP_NUM_THREADS=4 and --data images/training_set.
- The harness JSON matches the calculations in both report tools. Their default run lists use explicitly named files.
- The sealed test and outside test were excluded. Accuracy on either set remains unverified.
