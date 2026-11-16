# Abdallah pipeline: connected visual index

Read in order. Blue = input/whole sign; teal = digits/specialist; orange = decisions/referee; purple = training/folds; yellow = notes; red = locked test.

| Image | One-line takeaway |
| --- | --- |
| [01 — Data](01-the-data.png) | 6,960 photos represent 232 real signs, filmed 30 times each. |
| [02 — Locked test](02-locking-the-test.png) | Entire signs split into 185 teaching signs and 47 test signs. |
| [03 — Five folds](03-building-the-folds.png) | Whole-sign groups rotate through checking, with exact counts and scores. |
| [04 — Membership 1–3](04-exact-fold-membership-1.png) | Every checked track ID in groups 1–3 is listed. |
| [05 — Membership 4–5](05-exact-fold-membership-2.png) | Remaining IDs and teaching class counts complete the split. |
| [06 — Inside a fold](06-inside-one-fold.png) | Copies follow their source sign; unseen-sign scores teach the referee. |
| [07 — Whole-sign look](07-whole-sign-features.png) | Shape, redness and texture provide 4,544 numbers, squeezed to 192. |
| [08 — Digit look](08-digit-features.png) | Digit-band and centre measurements provide 4,260 numbers, squeezed to 192. |
| [09 — Decision](09-the-decision.png) | Judge 1 routes speed predictions to a referee receiving two separate scores. |
| [10 — Judge 1 candidates](10-testing-judge-1.png) | Candidates replace one chair; specialist and referee are unused. |
| [11 — Earlier candidates](11-earlier-model-tests.png) | Round 1 used earlier 1,800-number features and mostly fixed settings. |
| [12 — Specialist candidates](12-testing-judge-2.png) | Candidates use true speed-sign images without Judge 1 routing or referee. |
| [13 — Protocol comparison](13-todays-check-vs-screening.png) | Current held-out checking and older seat screening use different partitions. |

## Sources and accuracy decisions

Read-only sources: Abdallah/train.py; pipeline/config.py, images.py, features.py, classifier.py, augment.py, training.py; research/sweep.py and methods.py; Docs/agents.md sections 2, 3 and 7; split membership/class counts and fold membership/accuracy/errors in research/results/train_holdout_cv.json. Photo reference: Training_Set/0/00000_00004_00013.png.

- Current code/report takes precedence over older documentation describing training on all 6,960 images.
- Round 1 is verified: 15% crop, 48×48 resize, equalised-grey HOG 900 + redness HOG 900, nine unsigned directions, no texture block. Round 3 uses today's 4,544 features.
- **Correction to the brief:** polynomial SVM degree 2 was tried at C = 1 **and** C = 10. Most other candidates used fixed settings; RBF SVM settings were searched too.
- The no-squeeze forest receives 4,544 rescaled numbers; usual candidates receive 192 transformed numbers. The referee receives exactly two scores.
- Specialist screening covers 81 signs / 2,430 originals, derived from the two speed classes. Charts show documented clean errors. Screening also recorded weighted F1 and checks after one fake defect.
- All 185 training IDs appear exactly once across pages 04–05. A fold's training membership is the union of the other four groups. Multiply listed class sign counts by 30 for original-image counts.
- Copies are prepared once and selected by source sign. A Speed 20 damaged copy is jittered before damage in both protocols. Inner held-out speed signs and all their copies are excluded from both judges; other teaching classes remain available to Judge 1.
- Present test signs are excluded from current fitting but appeared in older screening. This is not a fresh external dataset untouched by historical model selection.

## Assumptions and “not verified”

- **Not verified:** whether only four Speed 20 teaching signs caused fold 5's lower score. The count and score are verified; page 03 labels causation uncertain.
- Balancing is approximate with indivisible signs. Exact saved memberships replace any invented assignment order.
- Chairs and whistle are teaching metaphors. Small photo/region/edge illustrations are explanatory, not pixel-exact exported arrays. Seat tests bypass unused stages while keeping their positions visible.
- “Today” means the current workspace sources and saved report. No models were trained or evaluated. No Python was run; no Python caches were created. No existing project files were changed.

Arithmetic shown in the images:

$$232\times30=6{,}960$$

```md
$$232\times30=6{,}960$$
```

$$5{,}550\times4+180\times10=24{,}000$$

```md
$$5{,}550\times4+180\times10=24{,}000$$
```

$$1{,}800+1{,}800+944=4{,}544,\qquad432+336+2{,}916+576=4{,}260$$

```md
$$1{,}800+1{,}800+944=4{,}544,\qquad432+336+2{,}916+576=4{,}260$$
```

## Output and cleanup audit

Temporary-image deletion was attempted using exact paths, but the environment denied deletion under Codex home. Permission escalation is unavailable in this run. Final size accounting follows below.


Pixel index ranges on page 08 are zero-based and inclusive; thumbnail sizes are width by height.

- Delivered: 13 PNGs, all 1536×1024; PNG total **29,342,500 bytes (29.34 MB)**, plus this index.
- Codex-home generation total: **48,690,762 bytes (48.69 MB)** across 22 temporary PNGs, including rejected revisions.
- Temporary files deleted: **0**; temporary bytes remaining: **48,690,762**. Windows returned Access denied on the first exact-path deletion; this environment does not permit approval escalation.
- Temporary directory: `C:\Users\LOQ\.codex\generated_images\01a1e0f6-80ef-7e32-882a-896caa6bfd5b`.
- The deliverable folder is under 50 MB. Because temporary deletion was denied, the combined new-file footprint is about **78.04 MB**; the requested cleanup and overall footprint limit could not both be satisfied in this environment.
- Review: every delivered page was opened and read; diagram errors were regenerated. Membership checks confirmed 185 unique checking tracks, an exact match to the training-track union, and zero overlap with locked test tracks. Existing project changes visible before this work were left untouched.
