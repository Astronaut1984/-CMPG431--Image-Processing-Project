"""
run_ali.py - Ali's pipeline, with his current control panel, on the 23 active splits + the outside test.

    py -3.13 -m comparison.run_ali [--smoke N]      (from Abdallah/; resumes if stopped)

- Configuration = the "Tier-1 Executive Control Panel" cell of ali/notebooks/
  traffic_sign_master_pipeline.ipynb (his "Option A champion", the one ali/models/model.joblib
  was trained with): BASELINE mode, 48x48 reflect canvas, signed HOG + HSV colour histogram +
  shape + LBP + spatial disc colour (4,998 numbers), StandardScaler + CatBoost (600 trees,
  depth 6, learning rate 0.05, balanced class weights; GPU when CUDA is available).
- Ali's own code (ali/src) does everything: reading, preprocessing, normalising, features, model.
  Nothing in ali/ is edited, and his on-disk feature cache is NOT used (it would write one large
  file per photo list); features are made once in memory for the 6,960 photos and the 4,500
  outside photos.
- Same protocol as run_abdallah.py: 5 fold models per split; one model per test id trained on
  ALL non-test signs (Ali's own benchmark trains on fold_1_train only; here both pipelines get
  the same, larger training set).
Writes comparison/results/ali_runs.json (layout in comparison/common.py).
"""
import argparse
import sys
import time

import numpy as np

from comparison import common as C

sys.path.insert(0, str(C.REPO))
import ali.src.models as ali_models                                         # noqa: E402
from ali.src.config import ClassifierType, ControlPanel, PipelineMode        # noqa: E402
from ali.src.features import CombinedFeatureExtractor, extract_all_cached   # noqa: E402
from ali.src.foundations import CanonicalNormalizer                         # noqa: E402
from ali.src.models import build_classifier                                 # noqa: E402
from ali.src.preprocessing import preprocess_image                          # noqa: E402
from catboost.utils import get_gpu_device_count                             # noqa: E402

# Ali's code picks CatBoost's GPU mode only if a test fit with XGBoost on CUDA succeeds. XGBoost is
# not installed here, so his check would silently say "no GPU" and train on the CPU (7 min for 100
# photos). CatBoost itself sees the GPU, so his check's answer is set from CatBoost directly.
ali_models._CUDA_AVAILABLE = get_gpu_device_count() > 0

OUT = C.RESULTS / "ali_runs.json"


def control_panel():
    """Copied from the notebook's control-panel cell (cell 4), unchanged."""
    return ControlPanel(
        mode=PipelineMode.BASELINE,
        canonical={"target_size": (48, 48), "pad_mode": "reflect"},
        features={"use_hog": True, "signed_hog": True, "use_color_hist": True, "use_shape_geometry": True,
                  "use_lbp": True, "use_spatial_disc_color": True},
        model={"classifier_type": ClassifierType.CATBOOST, "cb_iterations": 600, "cb_depth": 6,
               "cb_learning_rate": 0.05, "class_weight": "balanced"},
    )


def classifier(cp):
    """Ali's classifier exactly as his build_classifier makes it (StandardScaler + CatBoost). Only
    CatBoost's resource settings are lowered so the laptop stays usable; per CatBoost's docs these
    change speed and memory, not the model: 8 CPU threads (on GPU they only feed data), half the
    GPU memory instead of 95%, 256 MB of locked RAM instead of 1 GB, no catboost_info log folder."""
    clf = build_classifier(cp)
    clf.steps[-1][1].set_params(thread_count=8, gpu_ram_part=0.5, pinned_memory_size="256MB",
                                allow_writing_files=False)
    return clf


def features(paths, cp, ext, norm):
    X, _ = extract_all_cached(file_paths=paths, extractor=ext, config=cp, labels=None,
                              preprocessor=preprocess_image, normalizer=norm, use_cache=False)
    return np.asarray(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0, help="only time features + one fit on N photos per class")
    args = ap.parse_args()
    t0 = time.time()
    cp = control_panel()
    ext, norm = CombinedFeatureExtractor(cp), CanonicalNormalizer(cp.canonical)
    print(f"Ali control panel: {cp.summary_str()} | {cp.features.expected_total_dim()} features", flush=True)

    files = sorted(C.TRAIN_DIR.rglob("*.png"))
    names = [p.name for p in files]
    y = np.array([int(p.parent.name) for p in files])
    groups = np.array([f"{p.parent.name}_{p.name.split('_')[1]}" for p in files])

    if args.smoke:
        pick = np.concatenate([np.flatnonzero(y == c)[:args.smoke] for c in range(5)])
        ts = time.time()
        X = features([files[i] for i in pick], cp, ext, norm)
        per = (time.time() - ts) / len(pick)
        print(f"features {X.shape} in {time.time() - ts:.1f}s = {per * 1000:.0f} ms/photo "
              f"-> ~{per * (6960 + 4500) / 60:.0f} min for all", flush=True)
        ts = time.time()
        classifier(cp).fit(X, y[pick])
        print(f"one fit on {len(pick)} photos: {time.time() - ts:.1f}s", flush=True)
        return

    splits = C.active_splits()
    X = features(files, cp, ext, norm)
    print(f"training features {X.shape} ({time.time() - t0:.0f}s)", flush=True)
    out = {}
    for kind in ("clean", "damaged"):
        ofiles, oy, onames = C.outside_files(kind)
        out[kind] = (features(ofiles, cp, ext, norm), oy, onames)
    print(f"outside features ready ({time.time() - t0:.0f}s)", flush=True)

    rep = C.load_results(OUT) or {
        "pipeline": "Ali", "about": __doc__.strip().splitlines()[0], "control_panel": cp.summary_str(),
        "photos": {"names": names, "labels": y.tolist(), "tracks": groups.tolist()},
        "outside": {k: {"names": v[2], "labels": v[1].tolist()} for k, v in out.items()},
        "splits": {}, "tests": {}}
    assert rep["photos"]["names"] == names
    n = len(y)

    def fit_on(tracks):
        m = np.isin(groups, list(tracks))
        return classifier(cp).fit(X[m], y[m])

    fits_total = sum(5 * len(sh) + 1 for _, sh in C.order(splits))
    fits_done = 5 * len(rep["splits"]) + len(rep["tests"])
    started, fits_now = time.time(), 0
    for test_id, shuffles in C.order(splits):
        test = set(shuffles[0]["test_tracks"])
        if test_id not in rep["tests"]:
            ts = time.time()
            clf = fit_on(set(groups) - test)
            te = np.isin(groups, list(test))
            tp = np.full(n, -1)
            tp[te] = np.asarray(clf.predict(X[te])).ravel()
            r = {"test_pred": tp.tolist()}
            for kind, (oX, oy, _) in out.items():
                r[f"outside_{kind}"] = np.asarray(clf.predict(oX)).ravel().astype(int).tolist()
            r["seconds"] = time.time() - ts
            rep["tests"][test_id] = r
            C.save_results(OUT, rep)
            fits_now += 1
            print(f"[{test_id}] test {np.mean(tp[te] == y[te]):.4f} ({int(np.sum(tp[te] != y[te]))} wrong), "
                  f"outside clean {np.mean(np.array(r['outside_clean']) == out['clean'][1]):.4f}, damaged "
                  f"{np.mean(np.array(r['outside_damaged']) == out['damaged'][1]):.4f} ({r['seconds']:.0f}s)", flush=True)
        for s in shuffles:
            if s["id"] in rep["splits"]:
                continue
            ts = time.time()
            fold_of = s["fold_of_track"]
            fop = np.array([fold_of.get(g, 0) for g in groups])
            pred = np.full(n, -1)
            for k in range(1, 6):
                val = fop == k
                clf = fit_on([t for t, f in fold_of.items() if f != k])
                pred[val] = np.asarray(clf.predict(X[val])).ravel()
                fits_now += 1
            rep["splits"][s["id"]] = {"fold_pred": pred.tolist(), "fold_of_photo": fop.tolist(),
                                      "seconds": time.time() - ts}
            C.save_results(OUT, rep)
            pm = fop > 0
            done = fits_done + fits_now
            eta = (time.time() - started) / fits_now * (fits_total - done) / 60
            print(f"[{s['id']}] folds {np.mean(pred[pm] == y[pm]):.4f} ({int(np.sum(pred[pm] != y[pm]))} wrong "
                  f"of {int(pm.sum())}) ({time.time() - ts:.0f}s) | {done}/{fits_total} fits, ~{eta:.0f} min left",
                  flush=True)
    rep["elapsed_seconds_last_run"] = time.time() - t0
    C.save_results(OUT, rep)
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
