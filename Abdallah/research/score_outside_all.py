"""score_outside_all.py - score a model on EVERY outside-test folder (images/outside_tests), with and
without the sign-locating fix (research/locate.py, rule B: if the gate fires, re-centre; use the
re-centred answer when it is Speed 20 or 30).

    py -3.13 -m research.score_outside_all [--model model_candidate_all.joblib]      (from Abdallah/)

Writes research/results/outside_all.json (confusion matrix per folder and mode). Reporting only.
"""
import argparse
import json
import pathlib
import time

import joblib
import numpy as np
from joblib import Parallel, delayed

from pipeline.features import digit_features, stage1_features
from pipeline.images import decode_image
from pipeline.training import extract
from research import locate as L

ABD = pathlib.Path(__file__).resolve().parent.parent
OUT_ROOT = ABD / "images" / "outside_tests"


def folders():
    """Every leaf set: a folder whose children are the class folders 0-4."""
    return sorted(p for p in OUT_ROOT.rglob("*") if p.is_dir() and (p / "0").is_dir() and (p / "4").is_dir())


def cm(y, p):
    m = np.zeros((5, 5), int)
    np.add.at(m, (y, p), 1)
    return m.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_candidate_all.joblib")
    args = ap.parse_args()
    model = joblib.load(ABD / args.model)
    res = {"model": args.model, "sets": {}}
    t0 = time.time()
    for f in folders():
        files = sorted(f.rglob("*.png"))
        imgs = [decode_image(p.read_bytes()) for p in files]
        y = np.array([int(p.parent.name) for p in files])
        pred = model.predict_features(extract(imgs, stage1_features), extract(imgs, digit_features))
        loc = Parallel(n_jobs=8, backend="threading")(delayed(L.locate)(im) for im in imgs)
        fire = np.flatnonzero([d["fire"] for d in loc])
        fixed = pred.copy()
        if len(fire):
            re = [L.recentre(imgs[i], loc[i]["cx"], loc[i]["cy"], loc[i]["r"]) for i in fire]
            rp = model.predict_features(extract(re, stage1_features), extract(re, digit_features))
            use = np.isin(rp, (0, 1))
            fixed[fire[use]] = rp[use]
        name = f.relative_to(OUT_ROOT).as_posix()
        res["sets"][name] = {"photos": len(y), "gate_fires": int(len(fire)), "plain": cm(y, pred), "with_fix": cm(y, fixed)}
        print(f"{name:40s} {len(y):5d} photos  plain {np.mean(pred == y):.4f}  with fix {np.mean(fixed == y):.4f}  "
              f"(gate {len(fire)})  {time.time() - t0:.0f}s", flush=True)
        del imgs
    (ABD / "research" / "results" / "outside_all.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
