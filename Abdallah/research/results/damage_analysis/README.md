# How the course staff damaged our photos (idea 3, analysis step)

Made 2026-11-16 by `research/damage_analysis.py` from the labels of `research/defects.py` (accuracy: `../defect_labels_check.md`). All numbers in `stats.json`. No original GTSRB photo was downloaded: the "before" picture of a damaged photo is estimated from the same sign's neighbouring frames.

## The answer in short

- **The staff drew three kinds of damage:** dark see-through polygons, white see-through discs (glare), and short parallel white dashes (rain).
- **Usually one per photo.** 4,004 photos carry one of the three, 395 carry two, 3 carry all three, 2,558 carry none. Polygon + glare appear together on only 89 photos (499 if they were drawn independently), so the staff most likely picked **one kind per photo**. The remaining overlaps are partly detector mistakes.
- **Each frame is damaged on its own.** A polygon on one frame makes a polygon on the next frame no more likely (35% vs 33% by chance).
- **About 6 in 10 photos of a sign are damaged** (middle sign 63%; from 23% to 100%).
- **Darkness, blur and small size mostly come from the original photos, not the staff.** 707 of the 1,284 dark photos are as dark as their neighbouring frames; only about 260 are suddenly darker. The one sign seen at a strong angle (Priority, track 28) is dark, small and angled in all 30 frames: that is the original camera.
- **"Washed-out" is mostly giant glare:** 316 of the 357 washed photos also carry a glare disc that covers most of the photo.

![damaged vs before](examples_damaged_vs_before.png)

*Each pair: the photo as given, and the same sign estimated from its neighbouring frames (no "before" for blurry rows).*

## Each kind, measured

| | Dark polygon ("covered") | White disc ("glare") | Rain dashes ("streaks") |
|---|---|---|---|
| Photos | 2,274 (33%) | 1,528 (22%) | 1,001 (14%; detector catches ~70%) |
| Size | median 10% of the photo (10th-90th percentile: 3%-56%) | median 58% of the photo (13%-100%) | median 9 visible dashes (6-14), each about 15% of the photo width |
| Where | around the centre, reaching the edges (centre x: 17%-76% of the width) | around the centre | everywhere, background included |
| Shape | jagged, star-like: 4-7 corners, fills only 66% of its outline | round; 1 disc usually, up to 4 overlapping, sometimes rings | straight, parallel within a photo (median 6 degrees apart) |
| Colour | colourless grey-black (B, G, R all about 39) | colourless white (peak 226 of 255) | colourless white-grey |
| Strength | see-through: keeps about 36% of the brightness underneath (22%-51%), so the sign shows faintly through | see-through: about 41% white (24%-81%) | thin, semi-bright |
| Slant | - | - | different per photo: mostly between 45 and 135 degrees (steep); most common near vertical |

**By photo size** (share of photos with each label):

| Shorter side | Photos | Polygon | Glare | Rain | Dark | Washed |
|---|---:|---:|---:|---:|---:|---:|
| up to 32 px | 1,316 | 39% | 29% | 5% | 23% | 9% |
| 33-45 px | 2,560 | 32% | 23% | 11% | 20% | 6% |
| 46-64 px | 1,892 | 33% | 19% | 21% | 17% | 3% |
| 65 px and more | 1,192 | 27% | 17% | 21% | 12% | 1% |

- Rain is found far more often on big photos. Most likely our detector cannot see the dashes on tiny photos; it does not prove the staff drew less rain there.

**By class:** polygons 22%-39%, glare 13%-26%, rain 10%-26% of each class. "No trucks" photos are dark far more often (45%) than the others (0%-13%); Speed 20 photos are never dark. Full table in `stats.json` (`per_class`).

## What this means for drawing damage on outside photos (idea 3)

To copy the staff, an outside photo should get, independently per photo:
- no drawn damage about 4 times in 10;
- otherwise **one** of: a see-through dark jagged polygon (4-7 corners, 3%-56% of the photo, letting about a third of the brightness through), a see-through white disc or ring set (13%-100% of the photo, 25%-80% white), or 6-14 parallel short white dashes with one random steep slant;
- strength from medium to high, as the user asked.

**Not yet known** (needs the original GTSRB photos, a download that needs the user's OK):
- whether the staff also changed brightness, blur or JPEG quality on some photos (the ~260 suddenly-dark photos and ~100 suddenly-blurred ones hint at it, but polygons and glare confuse those numbers);
- the exact pixel difference between each given photo and its original.
