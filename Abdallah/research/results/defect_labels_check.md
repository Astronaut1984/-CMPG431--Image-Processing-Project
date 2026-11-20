# Damage labels: how they were made and how accurate they are

Labels: `research/results/defect_labels.csv` (one row per photo), made by `research/defects.py` on 2026-11-16.
Purpose: balance the new locked test and the folds by kind of damage. They are **not** used to score any model.

## How each photo is labelled

Each photo is compared with the other photos of the **same real sign a moment before and after** (up to 4 on each side), all shrunk to 48 x 48. The drawn damage changes from photo to photo, so what differs from the neighbours is mostly damage. Darkening damage is compared with the brighter neighbours, brightening damage with the darker ones, because the artist often drew damage on neighbouring frames too.

| Label | Means | Photos |
|---|---|---:|
| covered | a dark, colourless blob over the middle of the sign (the jagged polygons) | 2,274 (32.7%) |
| glare | a bright, colourless blob on the sign (soft white discs and rings) | 1,528 (22.0%) |
| streaks | 5 or more short bright dashes with one slant (drawn rain) | 1,001 (14.4%) |
| dark | very dark photo, or much darker than its neighbours | 1,284 (18.4%) |
| washed | bright and flat photo | 357 (5.1%) |
| blurry | detail lost with no other explanation | 251 (3.6%) |
| small | shorter side 32 px or less (far away) | 1,316 (18.9%) |
| clean | none of the above | 1,629 (23.4%) |

A photo can carry several labels: 3,469 photos have one damage kind, 1,484 have two, 86 have three.

## How accurate the labels are

Checked by eye on **200 random photos that were never used to tune the detectors** (Claude, at 128 px per photo). "Right" = the label is on a photo that really shows that damage; "caught" = share of photos showing that damage that got the label. Uncertain cases (mostly dark polygons on very dark photos, faint streaks) were left out of the count.

| Label | Right when given | Caught | Counted cases |
|---|---:|---:|---|
| covered | 84% (58 of 69) | 85% (58 of 68) | most misses: polygons on dark or blue signs |
| glare | 97% (32 of 33) | about 100% | |
| dark | about 100% (36 of 36) | about 97% | |
| washed | 100% (17 of 17) | 85% (17 of 20) | |
| streaks | 61% (14 of 23) | 70% (14 of 20) | weakest: thick dashes missed, large clean signs sometimes flagged |
| blurry | about 75% (18 of 24 in a separate check of flagged photos) | not measured | only 4 flagged in the 200, 0 of them clearly blurred; rare label |
| small | exact (measured from the file size) | exact | |

**Before the final version** (same detectors, first tuning round) blur was right only 19% of the time: glare, washing-out and polygons all erase detail and were mistaken for blur. Blur now needs "no other explanation".

## What this means for balancing

- Covered, glare, dark, washed and small are reliable enough to balance on.
- Streaks and blur are rough; they get half weight when the test and folds are chosen.
- The labels describe the damage drawn in our photos. They say nothing about how the hidden test was damaged.
