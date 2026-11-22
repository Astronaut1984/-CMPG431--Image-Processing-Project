"""
run_full.py - both pipelines trained ONCE on all 6,960 training photos (every sign), then scored on
the outside test (2,250 clean + 2,250 damaged GTSRB photos of signs never trained on).

    py -3.13 -m comparison.run_full            (from Abdallah/)

Same recipes as run_abdallah.py / run_ali.py, only the training set differs (all signs, no held-out test).
Writes comparison/results/full_runs.json: {pipeline: {"outside_clean": [...], "outside_damaged": [...], "seconds"}}
plus the outside labels.
"""
import time

import numpy as np

from comparison import common as C

OUT = C.RESULTS / "full_runs.json"


def run_abdallah():
    import train as T
    from pipeline.data import load_training_set
    from pipeline.features import digit_features, stage1_features
    from pipeline.images import decode_image
    from pipeline.training import extract
    ts = time.time()
    images, y, groups, _ = load_training_set(C.TRAIN_DIR)
    X1, X2, Y, G = T.training_rows(images, y, groups)
    del images
    clf = T.fit_model(X1, X2, Y, G, y, groups)
    r = {}
    for kind in ("clean", "damaged"):
        files, _, _ = C.outside_files(kind)
        ims = [decode_image(p.read_bytes()) for p in files]
        r[f"outside_{kind}"] = clf.predict_features(extract(ims, stage1_features), extract(ims, digit_features)).tolist()
    r["seconds"] = time.time() - ts
    return r


def run_ali():
    from comparison import run_ali as A
    ts = time.time()
    cp = A.control_panel()
    ext, norm = A.CombinedFeatureExtractor(cp), A.CanonicalNormalizer(cp.canonical)
    files = sorted(C.TRAIN_DIR.rglob("*.png"))
    y = np.array([int(p.parent.name) for p in files])
    clf = A.classifier(cp).fit(A.features(files, cp, ext, norm), y)
    r = {}
    for kind in ("clean", "damaged"):
        ofiles, _, _ = C.outside_files(kind)
        r[f"outside_{kind}"] = np.asarray(clf.predict(A.features(ofiles, cp, ext, norm))).ravel().astype(int).tolist()
    r["seconds"] = time.time() - ts
    return r


def main():
    rep = C.load_results(OUT) or {"outside": {k: C.outside_files(k)[1].tolist() for k in ("clean", "damaged")}}
    for name, fn in (("Abdallah", run_abdallah), ("Ali", run_ali)):
        if name in rep:
            continue
        rep[name] = fn()
        C.save_results(OUT, rep)
        for kind in ("clean", "damaged"):
            yt, p = np.array(rep["outside"][kind]), np.array(rep[name][f"outside_{kind}"])
            print(f"{name} outside {kind}: {np.mean(p == yt):.4f} ({int(np.sum(p != yt))} wrong)", flush=True)
        print(f"{name} done in {rep[name]['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
