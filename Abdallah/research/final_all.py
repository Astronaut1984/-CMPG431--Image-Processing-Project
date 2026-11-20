"""final_all.py - train the submission candidate on ALL 6,960 photos, then score the outside test once.

    py -3.13 -m research.final_all --data ../Training_Set [--corner]       (from Abdallah/)

- Training recipe = train.py (15% crop; originals + Speed 20 jitter + one damaged copy + 12%/18%
  crop copies), plus one corner copy per photo with --corner (research/corner_newfolds.py).
- Saves the model as model_candidate_all[_corner].joblib next to model.joblib. It does NOT
  replace model.joblib; predict.py keeps using the shipped model until the user decides.
- Scores images/outside_tests/clean and outside_tests/damaged (2,250 GTSRB test photos of our 5
  classes, from physical signs we never had). The outside test REPORTS; it never chooses.
Writes research/results/outside_score[_corner].json and .md.
"""
import argparse
import csv
import io
import json
import pathlib
import time

import joblib
import numpy as np

import train as T
from pipeline.data import load_training_set
from pipeline.features import digit_features, stage1_features
from pipeline.images import decode_image
from pipeline.training import extract

ABD = pathlib.Path(__file__).resolve().parent.parent
NAMES = {0: "Speed 20", 1: "Speed 30", 2: "No trucks", 3: "Priority", 4: "Straight"}


def load_outside(folder):
    files = sorted(p for p in (ABD / "images" / "outside_tests" / folder).rglob("*.png"))
    return [decode_image(p.read_bytes()) for p in files], np.array([int(p.parent.name) for p in files]), \
        [f"{p.parent.name}/{p.name}" for p in files]


def score(model, images, y):
    X1, X2 = extract(images, stage1_features), extract(images, digit_features)
    pred = model.predict_features(X1, X2)
    return pred, T.metrics(y, pred)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--corner", action="store_true")
    args = ap.parse_args()
    tag = "_corner" if args.corner else ""
    t0 = time.time()
    if args.corner:
        from research import corner_newfolds
        T.training_rows = corner_newfolds.training_rows_with_corners
    images, y, groups, _ = load_training_set(args.data)
    X1, X2, Y, G = T.training_rows(images, y, groups)
    print(f"{len(y)} photos -> {len(Y)} training rows ({time.time() - t0:.0f}s)", flush=True)
    model = T.fit_model(X1, X2, Y, G, y, groups)
    del X1, X2
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=("xz", 9))
    out_model = ABD / f"model_candidate_all{tag}.joblib"
    out_model.write_bytes(buf.getvalue())
    print(f"model saved: {out_model.name}, {buf.tell() / 1e6:.1f} MB ({time.time() - t0:.0f}s)", flush=True)

    rep = {"training_photos": len(y), "training_rows": len(Y), "corner_copies": args.corner,
           "model_file": out_model.name, "model_bytes": buf.tell()}
    rec = {r["file_name"]: r for r in csv.DictReader(open(ABD / "images" / "outside_tests" / "damaged" / "damage_record.csv",
                                                          encoding="utf-8"))} if True else {}
    for folder in ("clean", "damaged"):
        imgs, yy, names = load_outside(folder)
        pred, m = score(model, imgs, yy)
        r = {k: m[k] for k in ("accuracy", "weighted_f1", "macro_f1", "errors", "n_images", "confusion_matrix")}
        r["recall"] = {NAMES[c]: float(np.mean(pred[yy == c] == c)) for c in range(5)}
        if folder == "damaged":
            for key in ("strength", "combination"):
                groups_ = {}
                for n, p, t in zip(names, pred, yy):
                    g = rec[n][key]
                    groups_.setdefault(g, []).append(p == t)
                r[f"accuracy_by_{key}"] = {g: {"photos": len(v), "accuracy": float(np.mean(v))} for g, v in groups_.items()}
        rep[folder] = r
        print(f"outside {folder}: accuracy {m['accuracy']:.4f}, weighted F1 {m['weighted_f1']:.4f}, "
              f"errors {m['errors']}/{m['n_images']}", flush=True)
    rep["elapsed_seconds"] = time.time() - t0
    out = ABD / "research" / "results" / f"outside_score{tag}.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    md = [f"# Outside test score: model trained on all 6,960 photos{' + corner copies' if args.corner else ''}", "",
          "Outside test = the 2,250 GTSRB test photos of our 5 classes (signs we never had). Reported once; it never chooses.", "",
          "| Set | Accuracy | Weighted F1 | Mistakes | " + " | ".join(NAMES.values()) + " |", "|---|---:|---:|---:|" + "---:|" * 5]
    for f in ("clean", "damaged"):
        r = rep[f]
        md.append(f"| {f} | {r['accuracy']:.2%} | {r['weighted_f1']:.4f} | {r['errors']} | "
                  + " | ".join(f"{r['recall'][n]:.1%}" for n in NAMES.values()) + " |")
    for key in ("strength", "combination"):
        md += ["", f"**Damaged set by {key}**", "", "| Group | Photos | Accuracy |", "|---|---:|---:|"]
        md += [f"| {g} | {v['photos']} | {v['accuracy']:.2%} |" for g, v in rep["damaged"][f"accuracy_by_{key}"].items()]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
