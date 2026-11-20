"""
damage_analysis.py - how the course staff damaged our photos (idea 3, step "deep analysis").

    py -3.13 -m research.damage_analysis --data ../Training_Set          (from Abdallah/)

Uses the labels of research/defects.py and the same neighbour comparison: each damaged photo
is compared with the photos of the same sign a moment before and after. For every damage
kind it measures where the damage sits, how big it is, its colour, its strength, its shape,
how often it appears per class / photo size / frame number, and which kinds appear together.
No original (undamaged) GTSRB photo is used: the "before" picture is estimated from the
neighbouring frames, which carry different damage.

Writes research/results/damage_analysis/README.md, stats.json and example sheets.
"""

import argparse
import collections
import csv
import json
import pathlib

import cv2
import numpy as np

from pipeline.data import load_training_set
from research import defects as D

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results" / "damage_analysis"
DRAWN = ("covered", "glare", "streaks")
KINDS = ("covered", "glare", "streaks", "dark", "washed", "blurry", "small")
NAMES = {0: "Speed 20", 1: "Speed 30", 2: "No trucks", 3: "Priority", 4: "Straight"}
N = D.N


def pct(a, q):
    return [round(float(v), 3) for v in np.percentile(a, q)] if len(a) else []


def neighbours_of(idx_sorted, p, k=D.NEIGHBOURS):
    return [idx_sorted[q] for q in range(max(0, p - k), min(len(idx_sorted), p + k + 1)) if q != p]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    images, y, g, names = load_training_set(args.data)
    lab = {r["file_name"]: r for r in csv.DictReader(open(HERE / "results" / "defect_labels.csv", encoding="utf-8"))}
    L = {k: np.array([lab[n][k] == "1" for n in names]) for k in KINDS}
    frame = np.array([int(n.split("_")[2][:5]) for n in names])
    size = np.array([min(im.shape[:2]) for im in images])
    rs = [cv2.resize(im, (N, N), interpolation=cv2.INTER_AREA) for im in images]
    gray = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in rs]).astype(np.float32)
    sat = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2HSV)[..., 1] for im in rs]).astype(np.float32)

    poly, disc, rain, before = [], [], [], {}
    for t in np.unique(g):
        idx = np.flatnonzero(g == t)
        idx = idx[np.argsort(frame[idx])]
        for p, i in enumerate(idx):
            if not (L["covered"][i] or L["glare"][i] or L["streaks"][i] or L["dark"][i] or L["washed"][i]):
                continue
            nb = neighbours_of(idx, p)
            hi = cv2.erode(np.percentile(gray[nb], 70, axis=0), D.K3)
            lo = cv2.dilate(np.percentile(gray[nb], 30, axis=0), D.K3)
            before[i] = np.median(np.stack([rs[j] for j in nb]), axis=0).astype(np.uint8)
            gi = gray[i]
            if L["covered"][i]:          # the polygon: full frame here, to see where it really reaches
                m = (((gi < hi - 40) | ((gi < 0.5 * hi) & (gi < hi - 12))) & (sat[i] < 90)).astype(np.uint8)
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                n, labm, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
                if n > 1:
                    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                    blob = (labm == k).astype(np.uint8)
                    cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    c = max(cs, key=cv2.contourArea)
                    hull = cv2.contourArea(cv2.convexHull(c))
                    px = rs[i][blob.astype(bool)].astype(np.float32)
                    ref = hi[blob.astype(bool)]
                    poly.append({"area": blob.mean(), "cx": cen[k][0] / N, "cy": cen[k][1] / N,
                                 "solidity": cv2.contourArea(c) / hull if hull > 0 else 0,
                                 "corners": len(cv2.approxPolyDP(c, 0.04 * cv2.arcLength(c, True), True)),
                                 "grey": float(px.mean()), "b": float(px[:, 0].mean()), "g": float(px[:, 1].mean()),
                                 "r": float(px[:, 2].mean()), "keep": float(np.median(gi[blob.astype(bool)] / np.maximum(ref, 1))),
                                 "spread": float(gi[blob.astype(bool)].std())})
            if L["glare"][i]:
                m = ((gi > lo + 30) & (sat[i] < 70)).astype(np.uint8)
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, D.K3)
                n, labm, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
                if n > 1:
                    big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 0.01 * N * N]
                    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                    sel = labm == k
                    alpha = np.clip((gi[sel] - lo[sel]) / np.maximum(255 - lo[sel], 1), 0, 1)
                    disc.append({"area": float(sel.mean()), "total_area": float(m.mean()), "blobs": len(big),
                                 "cx": cen[k][0] / N, "cy": cen[k][1] / N, "peak": float(gi[sel].max()),
                                 "whiteness": float(np.median(alpha))})
            if L["streaks"][i]:
                m = ((gi > lo + 20) & (sat[i] < 90)).astype(np.uint8)
                n, labm, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
                ang, lens = [], []
                for k in range(1, n):
                    a, w, h = st[k, cv2.CC_STAT_AREA], st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
                    if not (2 <= a <= 40 and max(w, h) >= 3):
                        continue
                    yy, xx = np.nonzero(labm == k)
                    ev, evec = np.linalg.eigh(np.cov(np.vstack([xx, yy])))
                    if ev[1] < 3.0 * max(ev[0], 0.08):
                        continue
                    ang.append(np.degrees(np.arctan2(-evec[1, 1], evec[0, 1])) % 180)   # 0 = horizontal, 90 = vertical, image y up
                    lens.append(4 * np.sqrt(ev[1]))
                if ang:
                    a0 = float(np.median(ang))
                    rain.append({"marks": len(ang), "slant": a0, "length_px48": float(np.median(lens)),
                                 "slant_spread": float(np.median(np.abs((np.array(ang) - a0 + 90) % 180 - 90)))})

    S = {}
    S["photos"] = len(names)
    S["per_class"] = {NAMES[c]: {k: round(float(L[k][y == c].mean()), 4) for k in KINDS} for c in range(5)}
    bins = [(0, 32), (33, 45), (46, 64), (65, 999)]
    S["per_size"] = {f"{a}-{b}px": {"photos": int(((size >= a) & (size <= b)).sum()),
                                     **{k: round(float(L[k][(size >= a) & (size <= b)].mean()), 4) for k in KINDS if k != "small"}}
                     for a, b in bins}
    S["per_frame_third"] = {f"frames {a}-{b}": {k: round(float(L[k][(frame >= a) & (frame <= b)].mean()), 4) for k in DRAWN}
                            for a, b in ((0, 9), (10, 19), (20, 29))}
    drawn = np.stack([L[k] for k in DRAWN], 1)
    S["drawn_kinds_per_photo"] = {str(k): int(v) for k, v in sorted(collections.Counter(drawn.sum(1)).items())}
    pairs = {}
    for a in range(len(KINDS)):
        for b in range(a + 1, len(KINDS)):
            both = int((L[KINDS[a]] & L[KINDS[b]]).sum())
            expect = L[KINDS[a]].mean() * L[KINDS[b]].mean() * len(names)
            pairs[f"{KINDS[a]}+{KINDS[b]}"] = {"photos": both, "if_independent": round(float(expect))}
    S["pairs"] = pairs
    per_track = [float(drawn[g == t].any(1).mean()) for t in np.unique(g)]
    S["share_of_damaged_photos_per_sign"] = {"p10_p50_p90": pct(per_track, [10, 50, 90]),
                                            "min": round(min(per_track), 3), "max": round(max(per_track), 3)}
    # does damage repeat on consecutive frames more than chance? (independent drawing -> no)
    rep = {}
    for k in DRAWN:
        same = []
        for t in np.unique(g):
            idx = np.flatnonzero(g == t)
            v = L[k][idx[np.argsort(frame[idx])]]
            same.append(np.mean(v[1:] & v[:-1]))
        rep[k] = {"next_frame_also": round(float(np.mean(same) / max(L[k].mean(), 1e-9)), 3),
                  "if_independent": round(float(L[k].mean()), 3)}
    S["repeat_on_next_frame"] = rep

    def summary(rows, keys):
        return {k: pct([r[k] for r in rows], [10, 50, 90]) for k in keys}

    S["polygon"] = {"measured": len(poly), **summary(poly, ["area", "cx", "cy", "solidity", "corners", "grey", "b", "g", "r", "keep", "spread"])}
    S["glare"] = {"measured": len(disc), **summary(disc, ["area", "total_area", "blobs", "cx", "cy", "peak", "whiteness"])}
    S["streaks"] = {"measured": len(rain), **summary(rain, ["marks", "slant", "length_px48", "slant_spread"])}
    S["streak_slant_histogram_deg"] = dict(zip([f"{a}-{a+15}" for a in range(0, 180, 15)],
                                               np.histogram([r["slant"] for r in rain], bins=range(0, 181, 15))[0].tolist()))
    dark = L["dark"]
    S["dark"] = {"mean_grey_dark_photos_p10_p50_p90": pct([float(gray[i].mean()) for i in np.flatnonzero(dark)], [10, 50, 90]),
                 "mean_grey_all_p10_p50_p90": pct(gray.mean((1, 2)), [10, 50, 90])}
    (OUT / "stats.json").write_text(json.dumps(S, indent=1), encoding="utf-8")

    # example sheets: damaged photo next to its "before" (median of neighbouring frames)
    rng = np.random.default_rng(0)
    rows = []
    for k in ("covered", "glare", "streaks", "dark", "washed", "blurry"):
        cand = [i for i in np.flatnonzero(L[k]) if i in before] if k != "blurry" else list(np.flatnonzero(L[k]))
        pick = rng.choice(cand, 6, replace=False)
        tiles = []
        for i in pick:
            a = cv2.resize(images[i], (80, 80), interpolation=cv2.INTER_CUBIC)
            b = cv2.resize(before[i], (80, 80), interpolation=cv2.INTER_CUBIC) if i in before else np.full_like(a, 255)
            pair = np.hstack([a, np.full((80, 2, 3), 255, np.uint8), b])
            tiles.append(cv2.copyMakeBorder(pair, 2, 2, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        head = np.full((84, 80, 3), 255, np.uint8)
        cv2.putText(head, k, (2, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        rows.append(np.hstack([head] + tiles))
    cv2.imwrite(str(OUT / "examples_damaged_vs_before.png"), np.vstack(rows))
    print(json.dumps({k: S[k] for k in ("drawn_kinds_per_photo", "repeat_on_next_frame", "polygon", "glare", "streaks",
                                         "streak_slant_histogram_deg", "per_frame_third", "share_of_damaged_photos_per_sign")}, indent=1))


if __name__ == "__main__":
    main()
