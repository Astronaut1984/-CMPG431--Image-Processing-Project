"""
baseline_newfolds.py - today's pipeline, unchanged, on the new frozen folds (idea 2 baseline).

    py -3.13 -m research.baseline_newfolds --data ../Training_Set          (from Abdallah/)

- Folds: research/splits/folds.json (3 shuffles x 5 folds over the 185 signs outside the
  locked test, balanced by class and damage; see the fold rule in research/splits.py).
- The locked test (research/splits/locked_test.json) is NOT used: its photos are never
  trained on, scored or copied. This is the baseline any later candidate must beat on the folds.
- Training recipe = train.py exactly (training_rows, fit_model): originals + Speed 20 jitter
  + one damaged copy + 12%/18% crops; copies of a fold's checked signs are left out.
- Records per shuffle: accuracy, weighted and macro F1, mistakes, every fold's score and the
  spread between folds, recall per class (Speed 20 especially), accuracy per damage label,
  and every photo's answer.
Writes research/results/newfolds_baseline.json and .md.
"""

import argparse
import csv
import json
import pathlib
import time

import numpy as np

import train as T
from pipeline.data import load_training_set

HERE = pathlib.Path(__file__).resolve().parent
KINDS = ("covered", "glare", "streaks", "dark", "washed", "blurry", "small", "clean")
NAMES = {0: "Speed 20", 1: "Speed 30", 2: "No trucks", 3: "Priority", 4: "Straight"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "results" / "newfolds_baseline.json")
    args = ap.parse_args()
    t0 = time.time()

    folds = json.loads((HERE / "splits" / "folds.json").read_text())
    test_tracks = set(json.loads((HERE / "splits" / "locked_test.json").read_text())["test_tracks"])
    labels = {r["file_name"]: r for r in csv.DictReader(open(HERE / "results" / "defect_labels.csv", encoding="utf-8"))}

    images, y, groups, names = load_training_set(args.data)
    keep = np.flatnonzero(~np.isin(groups, list(test_tracks)))          # the locked test is dropped here
    assert len(keep) == 5550 and not set(groups[keep]) & test_tracks
    imgs = [images[i] for i in keep]
    yy, gg, nn = y[keep], groups[keep], [names[i] for i in keep]
    del images
    X1, X2, Y, G = T.training_rows(imgs, yy, gg)
    print(f"{len(keep)} fold photos, {len(Y)} training rows ({time.time() - t0:.0f}s)", flush=True)
    lab = {k: np.array([labels[n][k] == "1" for n in nn]) for k in KINDS}

    report = {"protocol": __doc__.strip().splitlines()[0], "photos": len(keep), "training_rows": len(Y),
              "shuffles": []}
    for sh in folds["shuffles"]:
        fold_of = np.array([sh["fold_of_track"][t] for t in gg])
        pred = np.empty_like(yy)
        per_fold = []
        for f in range(1, 6):
            val = fold_of == f
            tr_tracks = set(gg[~val])
            rows = np.isin(G, list(tr_tracks))
            clf = T.fit_model(X1[rows], X2[rows], Y[rows], G[rows], yy[~val], gg[~val])
            v = np.flatnonzero(val)
            pred[v] = clf.predict_features(X1[v], X2[v])                 # first rows of X1/X2 are the originals
            m = T.metrics(yy[v], pred[v])
            per_fold.append({"fold": f, "photos": int(val.sum()), "accuracy": m["accuracy"],
                             "weighted_f1": m["weighted_f1"], "errors": m["errors"],
                             "speed20_recall": float(np.mean(pred[v][yy[v] == 0] == 0)) if np.any(yy[v] == 0) else None})
            print(f"shuffle {sh['seed']} fold {f}: accuracy {m['accuracy']:.4f}, errors {m['errors']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            del clf
        m = T.metrics(yy, pred)
        report["shuffles"].append({
            "seed": sh["seed"], **{k: m[k] for k in ("accuracy", "weighted_f1", "macro_f1", "errors", "confusion_matrix")},
            "folds": per_fold,
            "fold_accuracy_mean": float(np.mean([f["accuracy"] for f in per_fold])),
            "fold_accuracy_spread": float(np.std([f["accuracy"] for f in per_fold])),
            "recall": {NAMES[c]: float(np.mean(pred[yy == c] == c)) for c in range(5)},
            "accuracy_by_damage": {k: {"photos": int(lab[k].sum()), "accuracy": float(np.mean(pred[lab[k]] == yy[lab[k]]))}
                                   for k in KINDS},
            "predictions": {n: int(p) for n, p in zip(nn, pred)},
        })
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
        s = report["shuffles"][-1]
        print(f"shuffle {sh['seed']}: accuracy {s['accuracy']:.4f}, weighted F1 {s['weighted_f1']:.5f}, "
              f"errors {s['errors']}, Speed 20 recall {s['recall']['Speed 20']:.2%}", flush=True)
    report["elapsed_seconds"] = time.time() - t0
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")

    S = report["shuffles"]
    md = ["# Baseline: today's pipeline on the new folds", "",
          "3 frozen shuffles x 5 folds over the 185 signs outside the locked test (5,550 photos). "
          "The locked test was not used. Code: `research/baseline_newfolds.py`.", "",
          "| Shuffle | Accuracy | Weighted F1 | Mistakes | Fold accuracies | Spread | Speed 20 recall |",
          "|---|---:|---:|---:|---|---:|---:|"]
    for s in S:
        md.append(f"| {s['seed']} | {s['accuracy']:.2%} | {s['weighted_f1']:.4f} | {s['errors']} | "
                  + " / ".join(f"{f['accuracy']:.1%}" for f in s["folds"])
                  + f" | {s['fold_accuracy_spread']:.2%} | {s['recall']['Speed 20']:.1%} |")
    md += ["", "**Recall per class** (share of each sign recognised)", "",
           "| Shuffle | " + " | ".join(NAMES.values()) + " |", "|---|" + "---:|" * 5]
    md += [f"| {s['seed']} | " + " | ".join(f"{s['recall'][n]:.1%}" for n in NAMES.values()) + " |" for s in S]
    md += ["", "**Accuracy by damage label** (labels: research/results/defect_labels_check.md)", "",
           "| Label | Photos | " + " | ".join(f"shuffle {s['seed']}" for s in S) + " |", "|---|---:|" + "---:|" * len(S)]
    md += [f"| {k} | {S[0]['accuracy_by_damage'][k]['photos']} | "
           + " | ".join(f"{s['accuracy_by_damage'][k]['accuracy']:.2%}" for s in S) + " |" for k in KINDS]
    args.out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
