"""final_all_anchor.py - the NEW pipeline (research/exp_digit_anchor.py: extra Speed 20/30 reader aligned on
the shared "0") trained on all 6,960 photos, scored on every outside set; compared with the current
pipeline's scores in research/results/outside_all.json. Reporting only.

    py -3.13 -m research.final_all_anchor --data images/training_set        (from Abdallah/)

Writes research/results/outside_all_anchor.json and prints the comparison.
"""
import argparse
import json
import pathlib
import time
from unittest.mock import patch

import numpy as np

import train as T
from pipeline.data import load_training_set
from pipeline.features import stage1_features
from pipeline.images import decode_image
from pipeline.training import extract
from research import exp_digit_anchor as A
from research.score_outside_all import OUT_ROOT, cm, folders

RES = pathlib.Path(__file__).resolve().parent / "results"


def summ(c):
    c = np.asarray(c, float)
    n, tp, sup, pr = c.sum(), np.diag(c), c.sum(1), c.sum(0)
    p = np.divide(tp, pr, out=np.zeros(5), where=pr > 0)
    r = np.divide(tp, sup, out=np.zeros(5), where=sup > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(5), where=(p + r) > 0)
    return n - tp.sum(), tp.sum() / n, (f * sup).sum() / n, f[sup > 0].mean(), r[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="images/training_set")
    args = ap.parse_args()
    t0 = time.time()
    images, y, groups, _ = load_training_set(args.data)
    with patch.object(T, "digit_features", A.digit_features):
        X1, X2, Y, G = T.training_rows(images, y, groups)
    print(f"{len(Y)} training rows ({time.time() - t0:.0f}s)", flush=True)
    model = A.fit_model(X1, X2, Y, G, y, groups)
    del X1, X2, images
    print(f"model fitted ({time.time() - t0:.0f}s)", flush=True)
    old = json.loads((RES / "outside_all.json").read_text())["sets"]
    res = {"sets": {}}
    rows = []
    for f in folders():
        files = sorted(f.rglob("*.png"))
        imgs = [decode_image(p.read_bytes()) for p in files]
        yy = np.array([int(p.parent.name) for p in files])
        pred = model.predict_features(extract(imgs, stage1_features), extract(imgs, A.digit_features))
        name = f.relative_to(OUT_ROOT).as_posix()
        res["sets"][name] = {"photos": len(yy), "plain": cm(yy, pred)}
        a, b = summ(old[name]["plain"]), summ(res["sets"][name]["plain"])
        rows.append((name, a, b))
        print(f"{name:32s} mistakes {int(a[0]):5d} -> {int(b[0]):5d}  wF1 {a[2]:.4f} -> {b[2]:.4f}  "
              f"Speed 20 {a[4]:.0%} -> {b[4]:.0%}  ({time.time() - t0:.0f}s)", flush=True)
    allo = np.sum([np.array(old[k]["plain"]) for k in res["sets"]], axis=0)
    alln = np.sum([np.array(v["plain"]) for v in res["sets"].values()], axis=0)
    a, b = summ(allo), summ(alln)
    res["pooled"] = {"current": allo.tolist(), "new": alln.tolist()}
    res["average_over_sets"] = {"current": np.mean([r[1] for r in rows], axis=0).tolist(),
                                "new": np.mean([r[2] for r in rows], axis=0).tolist()}
    (RES / "outside_all_anchor.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"ALL pooled: mistakes {int(a[0])} -> {int(b[0])}, accuracy {a[1]:.4f} -> {b[1]:.4f}, wF1 {a[2]:.4f} -> {b[2]:.4f}, "
          f"macro F1 {a[3]:.4f} -> {b[3]:.4f}, Speed 20 {a[4]:.1%} -> {b[4]:.1%}")


if __name__ == "__main__":
    main()
