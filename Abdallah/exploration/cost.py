"""
cost.py - model size and time per photo of a pipeline, measured like the shipped model.

    py -3.13 -m exploration.cost "base:digit" "ring:digit+anchor+templates"

Fits each part with the shipped recipe (sklearn StandardScaler -> randomized PCA -> RBF SVC, the
same as pipeline.classifier.make_svm; PCA 128 for the anchor like research/exp_digit_anchor.py) on
the pool of test 'new01' (185 signs, 5,550 photos + train.py's copies), saves it xz-compressed in
memory (as train.py does) to measure the size, then times features + answers for 300 photos one
at a time (single-photo latency, 1 BLAS thread). Nothing is written to disk.
"""
import io
import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "4"

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from exploration import common as C  # noqa: E402
from exploration import opinions as O  # noqa: E402
from exploration import s1_screen as SS  # noqa: E402
from pipeline.classifier import make_svm  # noqa: E402


def fit_part(fn, labels, test, k=192):
    X, T = C.rows("cost_" + fn.__name__ + str(labels), fn, labels=labels, all_originals=labels is None)
    _, y, groups, _ = C.photos()
    g, yy = groups[T["src"]], y[T["src"]]
    keep = ~np.isin(g, test) & (np.ones(len(g), bool) if labels is None else np.isin(yy, labels))
    m = make_svm(pca=k).fit(np.asarray(X[np.flatnonzero(keep)], np.float32), yy[keep])
    C.drop_rows()
    return m


def size_mb(obj):
    buf = io.BytesIO()
    joblib.dump(obj, buf, compress=("xz", 9))
    return buf.tell() / 1e6


def main():
    test = next(s for s in C.all_splits() if s["id"] == "new01_s0")["test_tracks"]
    images, y, groups, _ = C.photos()
    rng = np.random.default_rng(0)
    sample = [images[i] for i in rng.choice(np.flatnonzero(np.isin(groups, test)), 300, replace=False)]
    reg = SS.registry()
    for p in sys.argv[1:]:
        s1, ops = p.split(":")
        ops = [o for o in ops.split("+") if o]
        f1 = reg[s1]["feature"]
        parts = {"stage1": (f1, fit_part(f1, None, test))}
        for o in ops:
            op = O.OPINIONS[o]
            if o == "templates":
                X, T = C.rows("cost_tpl", op["feature"], labels=C.PAIR, all_originals=False)
                g = groups[T["src"]]
                r = np.flatnonzero(~np.isin(g, test))
                ctx = {"src": T["src"], "kind": T["kind"], "group": g, "y": y[T["src"]]}
                parts[o] = (op["feature"], op["fit"](X, r, y[T["src"]][r], ctx).m)
                C.drop_rows()
            else:
                parts[o] = (op["feature"], fit_part(op["feature"], C.PAIR, test, k=128 if o == "anchor" else 192))
        mb = size_mb({k: v[1] for k, v in parts.items()})
        with threadpool_limits(1):
            t = time.perf_counter()
            for im in sample:
                for name, (fn, m) in parts.items():
                    x = np.asarray(fn(im), np.float32)[None]
                    if name == "templates":
                        m.decision_function(x)
                    else:
                        m.decision_function(x)
            ms = (time.perf_counter() - t) / len(sample) * 1000
        print(f"{p}: model {mb:.1f} MB (xz), {ms:.2f} ms per photo (all parts, one photo at a time, 1 thread)", flush=True)


if __name__ == "__main__":
    main()
