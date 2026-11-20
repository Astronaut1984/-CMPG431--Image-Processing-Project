"""
defects.py - label the damage in every training photo (idea 2: balance the test and folds by damage).

    py -3.13 -m research.defects --data ../Training_Set          (from Abdallah/)

Writes research/results/defect_labels.csv: one row per photo with its size, raw detector
scores and one yes/no column per damage kind.

The key trick: the 30 photos of one real sign (a track) show the same sign a moment apart,
and the drawn damage changes from photo to photo. So each photo is compared with its
**neighbouring frames** (up to 4 before and 4 after, itself excluded), all resized to 48 x 48.
The neighbours match it in size, framing and light far better than a whole-track average,
so what differs is mostly the damage drawn on this photo.
Damage only ever darkens (polygons) or only brightens (glare, streaks), and it is often drawn
on several neighbours too. So dark damage is measured against the BRIGHTER neighbours (70th
percentile per pixel) and bright damage against the DARKER ones (30th percentile).

Damage kinds (a photo can have several):
    covered    inside the central 60% (where the sign is; the background moves between
               frames), a colourless blob much darker than the brighter neighbours, by 40 grey
               levels or (in dark photos) to under half their value   largest blob >= 1.5%
    glare      a bright, colourless blob much brighter than the darker neighbours, inside
               the sign area (the soft white discs and rings)       largest blob >= 6% of the photo
    streaks    at least 5 short bright dashes (thin or thick) sharing one slant, spread over
               at least 3 quarters of the photo (drawn rain / snow)
    dark       mean grey below 45 (of 255), or below 0.6 x the neighbours' mean
    washed     bright and flat: mean above 150 with spread below 35, or brighter than the
               neighbours (x 1.5) with much less spread (x 0.7)
    blurry     detail relative to contrast (Laplacian variance / grey variance) below
               0.5 x the neighbours', or below the 10th percentile of all photos, AND no
               covered / glare / washed label (those erase detail too, so they would be
               mistaken for blur)
    small      shorter side at most 32 px (a far-away sign)
    clean      none of the above

Detectors are simple and imperfect. Their measured accuracy (a by-eye check of 200 random
photos) is recorded in research/results/defect_labels_check.md. They are used to BALANCE
splits, not to score anything.
"""

import argparse
import csv
import pathlib

import cv2
import numpy as np

from pipeline.data import load_training_set

N = 48                                           # every photo is compared at 48 x 48
K3 = np.ones((3, 3), np.uint8)
INNER = np.zeros((N, N), bool)
INNER[6:42, 6:42] = True                         # the sign area (photos keep about 10% border)
CENTRE = np.zeros((N, N), bool)
CENTRE[10:38, 10:38] = True                      # the middle of the sign, where occluders are drawn
NEIGHBOURS = 4                                   # frames compared on each side

THRESHOLDS = dict(covered=0.015, glare=0.06, streaks=5, dark_abs=45, dark_rel=0.6,
                  washed_mean=150, washed_std=35, washed_mean_rel=1.5, washed_std_rel=0.7,
                  blurry_rel=0.5, blurry_pct=10, small=32)
KINDS = ("covered", "glare", "streaks", "dark", "washed", "blurry", "small")


def _components(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return n, lab, st


def largest_blob(mask):
    """Area of the largest connected blob, as a fraction of the photo."""
    n, _, st = _components(mask)
    return float(st[1:, cv2.CC_STAT_AREA].max() / mask.size) if n > 1 else 0.0


def parallel_marks(mask):
    """Largest number of short dashes (2-40 px, clearly longer than wide) that share one slant
    (within 15 degrees) and are spread over at least 3 quarters of the photo; else 0."""
    n, lab, st = _components(mask)
    angles, quarter = [], []
    for k in range(1, n):
        a, w, h = st[k, cv2.CC_STAT_AREA], st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        if not (2 <= a <= 40 and max(w, h) >= 3):
            continue
        ys, xs = np.nonzero(lab == k)
        ev, evec = np.linalg.eigh(np.cov(np.vstack([xs, ys])))
        if ev[1] < 3.0 * max(ev[0], 0.08):                   # not a dash
            continue
        angles.append(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180)
        quarter.append(2 * int(ys.mean() >= N / 2) + int(xs.mean() >= N / 2))
    angles, quarter = np.array(angles), np.array(quarter)
    best = 0
    for a0 in angles:
        same = np.abs((angles - a0 + 90) % 180 - 90) <= 15
        if len(set(quarter[same])) >= 3:
            best = max(best, int(same.sum()))
    return best


def detail(gray):
    """Fine detail relative to contrast: unchanged when a photo is only darker or lighter."""
    return float(cv2.Laplacian(gray, cv2.CV_32F).var() / (gray.var() + 25.0))


def measure(images, groups, names):
    """Raw detector scores for every photo (dict of arrays)."""
    frame = np.array([int(n.split("_")[2].split(".")[0]) for n in names])
    rs = [cv2.resize(im, (N, N), interpolation=cv2.INTER_AREA) for im in images]
    gray = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in rs]).astype(np.float32)
    sat = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1] for im in rs]).astype(np.float32)
    det = np.array([detail(gr) for gr in gray])
    S = {k: np.zeros(len(images), np.float32) for k in
         ("covered", "glare", "streaks", "mean", "std", "mean_rel", "std_rel", "detail", "detail_rel")}
    S["size"] = np.array([min(im.shape[:2]) for im in images], np.float32)
    S["detail"] = det.astype(np.float32)
    for t in np.unique(groups):
        idx = np.flatnonzero(groups == t)
        idx = idx[np.argsort(frame[idx])]
        for p, i in enumerate(idx):
            nb = [idx[q] for q in range(max(0, p - NEIGHBOURS), min(len(idx), p + NEIGHBOURS + 1)) if q != p]
            hi =cv2.erode(np.percentile(gray[nb], 70, axis=0), K3)      # brighter neighbours, 1 px slack
            lo = cv2.dilate(np.percentile(gray[nb], 30, axis=0), K3)     # darker neighbours, 1 px slack
            gi = gray[i]
            dark = (((gi < hi - 40) | ((gi < 0.5 * hi) & (gi < hi - 12))) & (sat[i] < 90) & CENTRE).astype(np.uint8)
            dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            bright = ((gi > lo + 30) & (sat[i] < 70) & INNER).astype(np.uint8)
            bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, K3)
            marks = ((gi > lo + 20) & (sat[i] < 90)).astype(np.uint8)
            S["covered"][i] = largest_blob(dark)
            S["glare"][i] = largest_blob(bright)
            S["streaks"][i] = parallel_marks(marks)
            S["mean"][i], S["std"][i] = gi.mean(), gi.std()
            S["mean_rel"][i] = gi.mean() / max(np.median(gray[nb].mean((1, 2))), 1.0)
            S["std_rel"][i] = gi.std() / max(np.median(gray[nb].std((1, 2))), 1.0)
            S["detail_rel"][i] = det[i] / max(np.median(det[nb]), 1e-6)
    return S


def label(S, T=THRESHOLDS):
    """Yes/no per damage kind from the raw scores."""
    L = {
        "covered": S["covered"] >= T["covered"],
        "glare": S["glare"] >= T["glare"],
        "streaks": S["streaks"] >= T["streaks"],
        "dark": (S["mean"] < T["dark_abs"]) | (S["mean_rel"] < T["dark_rel"]),
        "washed": ((S["mean"] > T["washed_mean"]) & (S["std"] < T["washed_std"])) |
                  ((S["mean_rel"] > T["washed_mean_rel"]) & (S["std_rel"] < T["washed_std_rel"])),
        "small": S["size"] <= T["small"],
    }
    L["blurry"] = (((S["detail_rel"] < T["blurry_rel"]) | (S["detail"] < np.percentile(S["detail"], T["blurry_pct"])))
                   & ~L["covered"] & ~L["glare"] & ~L["washed"])
    L["clean"] = ~np.any(np.stack([L[k] for k in KINDS]), axis=0)
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent / "results" / "defect_labels.csv"))
    args = ap.parse_args()
    images, y, groups, names = load_training_set(args.data)
    S = measure(images, groups, names)
    L = label(S)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        score_cols = ["size", "covered", "glare", "streaks", "mean", "std", "mean_rel", "std_rel", "detail", "detail_rel"]
        w.writerow(["file_name", "class", "track", *[f"score_{c}" for c in score_cols], *KINDS, "clean"])
        for i, n in enumerate(names):
            w.writerow([n, int(y[i]), groups[i], *[f"{S[c][i]:.4g}" for c in score_cols],
                        *[int(L[k][i]) for k in KINDS], int(L["clean"][i])])
    print(f"wrote {args.out}")
    for k in (*KINDS, "clean"):
        print(f"  {k:8s} {L[k].sum():5d} photos ({L[k].mean():.1%})")


if __name__ == "__main__":
    main()
