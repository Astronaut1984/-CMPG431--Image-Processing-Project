"""
final_check.py - submitted pipeline vs F on fresh splits (not the 5 FreeSearch/Techniques splits) + both trained on ALL
photos and scored on the outside test. Same protocol as Techniques/full.py; features computed once and shared
(both pipelines have the same stage 1; the submitted stage 2 = the first part of F's stage-2 features).

    py -3.13 -m Techniques.final_check [n_splits] [workers]      (from Abdallah/)

Writes Techniques/results/final_check/<pipe>.json and prints a summary.
"""
import json
import os
import pathlib
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from comparison import common as C  # noqa: E402
from exploration import common as E  # noqa: E402
from pipeline.images import decode_image  # noqa: E402
from Techniques import full  # noqa: E402
from Techniques.screen import SPLITS as USED  # noqa: E402

OUT = HERE / "results" / "final_check"
OUT.mkdir(parents=True, exist_ok=True)
CFG = json.loads((HERE / "configs.json").read_text())
PIPES = {"submitted": CFG["shipped"], "F": CFG["F_anchor_tmpl"]}


def metrics(yt, yp):
    return {"n": int(len(yt)), "wrong": int(np.sum(yt != yp)), "acc": float(np.mean(yt == yp)),
            "wf1": float(f1_score(yt, yp, average="weighted")), "mf1": float(f1_score(yt, yp, average="macro"))}


def main():
    n_splits = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    fresh = [s["id"] for s in C.active_splits() if s["id"] not in USED]
    assert len(fresh) == 18, fresh
    chosen = random.Random(20261126).sample(fresh, n_splits)
    (OUT / "CHOSEN.txt").write_text(f"seed 20261126, {n_splits} of {len(fresh)} fresh splits (excluded {USED}): {chosen}\n")
    print("splits:", chosen, flush=True)
    t0 = time.time()
    images, y, groups, _ = E.photos()
    n = len(y)
    X1, X2P, P, X2O, Y, G, f1, f2 = full.rows_for(PIPES["F"])          # F's stage-2 = digit + anchor + ink thumbnail
    from exploration import opinions as O
    d_sub = np.asarray(O.digit_feat(images[0], crop=0.15), np.float32).ravel().size
    X2 = {"submitted": (X2P[:, :d_sub], X2O[:, :d_sub]), "F": (X2P, X2O)}
    outside = {}
    for kind in ("clean", "damaged"):
        files, oy, _ = C.outside_files(kind)
        ims = [decode_image(p.read_bytes()) for p in files]
        o2 = full.ext(f2, ims)
        outside[kind] = (full.ext(f1, ims), {"submitted": o2[:, :d_sub], "F": o2}, np.asarray(oy))
    print(f"features ready ({time.time() - t0:.0f}s): rows {X1.shape}, pair {X2P.shape}", flush=True)
    splits = E.split_by_id(chosen)

    def fit_on(pipe, tracks):
        r = np.isin(G, list(tracks)); o = np.isin(groups, list(tracks))
        rp = r[P]
        pidx = np.searchsorted(np.flatnonzero(r), P[rp])
        return full.fit_model(PIPES[pipe], X1[r], Y[r], G[r], y[o], groups[o], X2[pipe][0][rp], pidx)

    def job(pipe, sid, k):
        ts = time.time()
        with threadpool_limits(max(1, 18 // workers)):
            if sid == "ALL":
                m = fit_on(pipe, sorted(set(groups)))
                tf = time.time() - ts
                tq = time.time()
                res = {kind: m.predict(o1, o2[pipe]).tolist() for kind, (o1, o2, _) in outside.items()}
                return pipe, sid, k, {"pred": res, "fit_s": tf, "predict_ms_per_photo": 1000 * (time.time() - tq) / 4500}
            sp = splits[sid]
            if k == "test":
                test = set(sp["test_tracks"])
                m = fit_on(pipe, sorted(set(groups) - test))
                rows = np.isin(groups, list(test))
            else:
                fop = E.fold_of_photo(sp, groups)
                m = fit_on(pipe, [t for t, f in sp["fold_of_track"].items() if f != k])
                rows = fop == k
            idx = np.flatnonzero(rows)
            return pipe, sid, k, {"idx": idx.tolist(), "pred": m.predict(X1[:n][rows], X2[pipe][1][rows]).tolist(),
                                  "fit_s": time.time() - ts}

    jobs = [(p, "ALL", "all") for p in PIPES] + [(p, s, k) for s in chosen for p in PIPES for k in (1, 2, 3, 4, 5, "test")]
    res = {p: {} for p in PIPES}
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(job, *j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            p, s, k, r = f.result()
            res[p][f"{s}/{k}"] = r
            print(f"[{time.time() - t0:5.0f}s] {i}/{len(jobs)} {p} {s} {k} ({r['fit_s']:.0f}s)", flush=True)
            (OUT / f"{p}.json").write_text(json.dumps(res[p]))
    summary = {"splits": chosen, "elapsed_s": time.time() - t0}
    for p in PIPES:
        cv, te = [], []
        for s in chosen:
            yy, pp = [], []
            for k in range(1, 6):
                r = res[p][f"{s}/{k}"]; yy += y[r["idx"]].tolist(); pp += r["pred"]
            cv.append(metrics(np.array(yy), np.array(pp)))
            r = res[p][f"{s}/test"]
            te.append(metrics(y[r["idx"]], np.array(r["pred"])))
        a = res[p]["ALL/all"]
        summary[p] = {"cv_per_split": cv, "test_per_split": te,
                      "cv_mean": {m: float(np.mean([c[m] for c in cv])) for m in ("wrong", "acc", "wf1", "mf1")},
                      "test_mean": {m: float(np.mean([c[m] for c in te])) for m in ("wrong", "acc", "wf1", "mf1")},
                      "outside": {kind: metrics(outside[kind][2], np.array(a["pred"][kind])) for kind in outside},
                      "all_data_fit_s": a["fit_s"], "predict_ms_per_photo": a["predict_ms_per_photo"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({p: {k: summary[p][k] for k in ("cv_mean", "test_mean", "outside", "all_data_fit_s", "predict_ms_per_photo")}
                      for p in PIPES}, indent=1))
    print("cv wrong per split:", {p: [c["wrong"] for c in summary[p]["cv_per_split"]] for p in PIPES})
    print("test wrong per split:", {p: [c["wrong"] for c in summary[p]["test_per_split"]] for p in PIPES})


if __name__ == "__main__":
    main()
