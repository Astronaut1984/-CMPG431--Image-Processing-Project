"""Run the stage-1 harness with bounded extraction and fold-model benchmarks."""

import functools
import json
import pickle
import time

import cv2
import numpy as np

from exploration import common as C, s1_screen


def profile_variant(variant, split):
    result = C.RESULTS / f"codex_profile_{variant['name']}.json"
    if result.exists():
        return variant

    fit = variant["fit"]
    predict = variant["predict"]
    feature = variant["feature"]

    def fit_with_context(X, rows, labels, ctx):
        nonlocal src
        src = ctx["src"]
        return fit(X, rows, labels, ctx)

    def predict_with_profile(model, X, rows):
        scores = predict(model, X, rows)
        if not result.exists():
            images, _, _, _ = C.photos()
            sample = rows[np.linspace(0, len(rows) - 1, min(80, len(rows)), dtype=int)]
            times = []
            one = np.array([0])
            for row in sample:
                start = time.perf_counter_ns()
                x = np.asarray(feature(images[src[row]], crop=0.15), np.float16).reshape(1, -1)
                predict(model, x, one)
                times.append((time.perf_counter_ns() - start) / 1e6)
            size = len(pickle.dumps(model, protocol=5))
            record = dict(split=split, photos=len(times), median_ms=float(np.median(times)), model_bytes=size)
            result.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            C.log(variant["name"], "profile", record)
        return scores

    src = None
    return dict(variant, fit=fit_with_context, predict=predict_with_profile)


def main():
    cv2.setNumThreads(1)
    C.RESULTS.mkdir(exist_ok=True)
    C.extract_rows = functools.partial(C.extract_rows, n_jobs=2, batch=256)
    compute = s1_screen.compute
    registry = s1_screen.registry

    def guarded_compute(name, split_ids, crops=(), n_jobs=1, overwrite=False):
        folder = s1_screen.cache_dir(name, crops)
        pending = [split for split in split_ids if overwrite or not (folder / f"{split}.npz").exists()]
        if not pending:
            return
        free = C.free_commit_gb()
        C.log(name, "free commit / RAM GB", free)
        if free is None or free[0] < 2.0:
            C.log("At least 2.0 GB free commit is required to start feature extraction.")
            raise SystemExit(2)
        variants = registry()
        variants[name] = profile_variant(variants[name], pending[0])
        s1_screen.registry = lambda: variants
        try:
            compute(name, pending, crops, n_jobs=1, overwrite=overwrite)
        finally:
            s1_screen.registry = registry

    s1_screen.compute = guarded_compute
    s1_screen.main()


if __name__ == "__main__":
    main()
