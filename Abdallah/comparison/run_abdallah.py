"""
run_abdallah.py - today's shipped pipeline (train.py recipe, unchanged) on the 23 active splits + the outside test.

    py -3.13 -m comparison.run_abdallah            (from Abdallah/; resumes if stopped)

- Features of all 6,960 photos and their training copies are made ONCE (train.training_rows:
  originals + Speed 20 jitter + one damaged copy + 12%/18% crop copies). Every copy keeps its
  source sign, so a fold or test model trains only on rows whose sign is in its training part.
  (train.py makes the copies per run; here the same recipe is drawn once for all splits.)
- Per split: 5 fold models (train.fit_model, including its inner combiner fit) -> every pool
  photo predicted by the model that never saw its sign.
- Per test id: one model on all non-test signs -> its test photos + all 4,500 outside photos.
Writes comparison/results/abdallah_runs.json (layout in comparison/common.py).
"""
import time

import numpy as np

import train as T
from comparison import common as C
from pipeline.data import load_training_set
from pipeline.features import digit_features, stage1_features
from pipeline.images import decode_image
from pipeline.training import extract

OUT = C.RESULTS / "abdallah_runs.json"


def fit_on(tracks, X1, X2, Y, G, y, groups):
    rows = np.isin(G, list(tracks))
    orig = np.isin(groups, list(tracks))
    return T.fit_model(X1[rows], X2[rows], Y[rows], G[rows], y[orig], groups[orig])


def main():
    t0 = time.time()
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    splits = C.active_splits()
    images, y, groups, names = load_training_set(C.TRAIN_DIR)
    assert len(y) == 6960
    X1, X2, Y, G = T.training_rows(images, y, groups)
    del images
    n = len(y)
    assert (G[:n] == groups).all()                        # first rows = the originals, in load order
    print(f"training rows {len(Y)} ({time.time() - t0:.0f}s)", flush=True)
    out_feats = {}
    for kind in ("clean", "damaged"):
        files, oy, onames = C.outside_files(kind)
        ims = [decode_image(p.read_bytes()) for p in files]
        out_feats[kind] = (extract(ims, stage1_features), extract(ims, digit_features), oy, onames)
    print(f"outside features ready ({time.time() - t0:.0f}s)", flush=True)

    rep = C.load_results(OUT) or {
        "pipeline": "Abdallah", "about": __doc__.strip().splitlines()[0],
        "photos": {"names": names, "labels": y.tolist(), "tracks": groups.tolist()},
        "outside": {k: {"names": v[3], "labels": v[2].tolist()} for k, v in out_feats.items()},
        "splits": {}, "tests": {}}
    assert rep["photos"]["names"] == names

    fits_total = sum(5 * len(sh) + 1 for _, sh in C.order(splits))
    fits_done = sum(5 for s in rep["splits"]) + len(rep["tests"])
    started = time.time()
    fits_now = 0
    for test_id, shuffles in C.order(splits):
        test = set(shuffles[0]["test_tracks"])
        pool = sorted(set(groups) - test)
        if test_id not in rep["tests"]:
            ts = time.time()
            clf = fit_on(pool, X1, X2, Y, G, y, groups)
            te = np.isin(groups, list(test))
            tp = np.full(n, -1)
            tp[te] = clf.predict_features(X1[:n][te], X2[:n][te])
            r = {"test_pred": tp.tolist(), "seconds": 0}
            for kind, (o1, o2, oy, _) in out_feats.items():
                r[f"outside_{kind}"] = clf.predict_features(o1, o2).tolist()
            r["seconds"] = time.time() - ts
            rep["tests"][test_id] = r
            C.save_results(OUT, rep)
            del clf
            fits_now += 1
            acc = np.mean(tp[te] == y[te])
            oc = np.mean(np.array(r["outside_clean"]) == out_feats["clean"][2])
            od = np.mean(np.array(r["outside_damaged"]) == out_feats["damaged"][2])
            print(f"[{test_id}] test {acc:.4f} ({int(np.sum(tp[te] != y[te]))} wrong), outside clean {oc:.4f}, "
                  f"damaged {od:.4f} ({r['seconds']:.0f}s)", flush=True)
        for s in shuffles:
            if s["id"] in rep["splits"]:
                continue
            ts = time.time()
            fold_of = s["fold_of_track"]
            fop = np.array([fold_of.get(g, 0) for g in groups])
            pred = np.full(n, -1)
            for k in range(1, 6):
                val = fop == k
                tr = [t for t, f in fold_of.items() if f != k]
                clf = fit_on(tr, X1, X2, Y, G, y, groups)
                pred[val] = clf.predict_features(X1[:n][val], X2[:n][val])
                del clf
                fits_now += 1
            rep["splits"][s["id"]] = {"fold_pred": pred.tolist(), "fold_of_photo": fop.tolist(),
                                      "seconds": time.time() - ts}
            C.save_results(OUT, rep)
            pool_m = fop > 0
            done = fits_done + fits_now
            eta = (time.time() - started) / fits_now * (fits_total - done) / 60
            print(f"[{s['id']}] folds {np.mean(pred[pool_m] == y[pool_m]):.4f} "
                  f"({int(np.sum(pred[pool_m] != y[pool_m]))} wrong of {int(pool_m.sum())}) "
                  f"({time.time() - ts:.0f}s) | {done}/{fits_total} fits, ~{eta:.0f} min left", flush=True)
    rep["elapsed_seconds_last_run"] = time.time() - t0
    C.save_results(OUT, rep)
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
