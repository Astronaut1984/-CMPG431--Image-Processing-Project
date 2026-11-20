"""
compare_original.py - what exactly the course staff changed in each training photo.

    py -3.13 -m research.compare_original          (from Abdallah/)

Needs the untouched GTSRB originals of our 5 classes in Abdallah/images/gtsrb_original_train/
(fetched 2026-11-16 from the official GTSRB archive, only these classes, saved as lossless PNG
under the same names as ours). Compares every photo of ../Training_Set with its original, pixel
by pixel, and writes research/results/ta_vs_original.csv (one row per photo) and
research/results/ta_vs_original.json (summary, and the accuracy of research/defects.py's
labels against this ground truth).

Per photo:
    changed_share   share of pixels that differ by more than 10 grey levels in any colour
    dark_share      share of pixels made darker by more than 20 levels (polygons, darkening)
    bright_share    share of pixels made brighter by more than 20 levels (glare, streaks, washing)
    bright_blob     largest connected brightened area (share of the photo)
    bright_marks    number of small brightened marks (streak dashes)
    mean_ratio      mean brightness, given / original
    std_ratio       contrast (grey spread), given / original
    detail_ratio    fine detail (Laplacian variance), given / original: < 1 blur, > 1 noise
    kind            the change, as read from those numbers (see classify())
"""

import csv
import json
import pathlib

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ABD = HERE.parent
TA, ORIG = ABD.parent / "Training_Set", ABD / "images" / "gtsrb_original_train"
KINDS = ("covered", "glare", "streaks", "dark", "washed", "blurry")


def measure(a, b):
    """a = given (staff) photo, b = original, both BGR uint8 of the same size."""
    d = a.astype(np.int16) - b.astype(np.int16)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dg = ga - gb
    darker, brighter = dg < -20, dg > 20
    n, lab, st, _ = cv2.connectedComponentsWithStats(brighter.astype(np.uint8), connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA] / brighter.size if n > 1 else np.zeros(0)
    marks = int(np.sum((st[1:, cv2.CC_STAT_AREA] >= 2) & (st[1:, cv2.CC_STAT_AREA] <= 0.01 * brighter.size))) if n > 1 else 0
    lap = lambda g: cv2.Laplacian(g, cv2.CV_32F).var()
    return {
        "identical": int(not np.any(d)),
        "changed_share": float((np.abs(d).max(2) > 10).mean()),
        "dark_share": float(darker.mean()), "bright_share": float(brighter.mean()),
        "bright_blob": float(areas.max()) if len(areas) else 0.0, "bright_marks": marks,
        "mean_ratio": float(ga.mean() / max(gb.mean(), 1)), "std_ratio": float(ga.std() / max(gb.std(), 1)),
        "detail_ratio": float(lap(ga) / max(lap(gb), 1e-3)),
    }


def classify(m):
    """The change, from the measured numbers. Order matters: whole-photo edits first."""
    if m["identical"]:
        return "none"
    if m["changed_share"] >= 0.9:                       # the whole photo was edited
        if m["mean_ratio"] < 0.8:
            return "global dark"
        if m["mean_ratio"] > 1.25:
            return "global bright"
        if m["detail_ratio"] < 0.6:
            return "global blur"
        if m["detail_ratio"] > 1.6:
            return "global noise"
        return "global other"
    kinds = []
    if m["dark_share"] >= 0.01:
        kinds.append("dark shape")
    if m["bright_blob"] >= 0.04:
        kinds.append("bright blob")
    elif m["bright_marks"] >= 4:
        kinds.append("bright marks")
    return " + ".join(kinds) or "small local change"


def main():
    rows = []
    for p in sorted(TA.rglob("*.png")):
        a = cv2.imread(str(p), cv2.IMREAD_COLOR)
        b = cv2.imread(str(ORIG / p.parent.name / p.name), cv2.IMREAD_COLOR)
        assert b is not None and a.shape == b.shape, p.name
        m = measure(a, b)
        rows.append({"file_name": p.name, "class": int(p.parent.name), **m, "kind": classify(m)})
    out = HERE / "results" / "ta_vs_original.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})

    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    S = {"photos": len(rows), "identical": sum(r["identical"] for r in rows),
         "kinds": dict(sorted(kinds.items(), key=lambda kv: -kv[1]))}
    # accuracy of the detector labels against the ground truth
    lab = {r["file_name"]: r for r in csv.DictReader(open(HERE / "results" / "defect_labels.csv", encoding="utf-8"))}
    truth = {
        "covered": lambda r: "dark shape" in r["kind"],
        "glare": lambda r: "bright blob" in r["kind"] or r["kind"] == "global bright",
        "streaks": lambda r: "bright marks" in r["kind"],
        "dark": lambda r: r["kind"] == "global dark",
        "blurry": lambda r: r["kind"] == "global blur",
        "clean": lambda r: r["kind"] == "none",
    }
    acc = {}
    for k, is_true in truth.items():
        t = np.array([is_true(r) for r in rows])
        l = np.array([lab[r["file_name"]][k] == "1" for r in rows])
        acc[k] = {"labelled": int(l.sum()), "truly": int(t.sum()), "both": int((l & t).sum()),
                  "right_when_given": round(float((l & t).sum() / max(l.sum(), 1)), 3),
                  "caught": round(float((l & t).sum() / max(t.sum(), 1)), 3)}
    S["detector_accuracy_vs_truth"] = acc
    (HERE / "results" / "ta_vs_original.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
