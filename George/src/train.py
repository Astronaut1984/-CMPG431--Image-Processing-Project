"""Run from the repo root:

    python -m src.train            # CV on the TRAIN split, refit on train, save model
    python -m src.train --final    # refit on ALL data (train + holdout), save model

1. load images + labels (train split, or everything with --final)
2. extract fixed (non-learned) features once, cached
3. stratified K-fold CV with the full Pipeline refit per fold   (skipped with --final)
4. write report (out-of-fold weighted F1, per-class, confusion matrix)
5. refit on the loaded data and save to model/ for predict.py

Logs go to the console and to results/<run-name>/train.log (train_final.log with --final).
Use --verbose for DEBUG detail.
"""

import argparse
import logging
import platform
import time

import joblib
import numpy as np
import sklearn

from .config import IMG_SIZE, MODEL_DIR, MODEL_PATH, N_SPLITS, RESULTS_DIR, SEED
from .data import get_groups, load_dataset
from .evaluate import cross_validate, write_report
from .features import extract_all
from .logging_utils import setup_logging
from .model import build_pipeline

log = logging.getLogger("train")


def main(run_name: str, final: bool):
    t_start = time.perf_counter()
    split = "all" if final else "train"

    log.info(
        "=== training run '%s' (%s) ===",
        run_name,
        "FINAL refit" if final else "CV on train split",
    )
    log.info(
        "python %s | numpy %s | sklearn %s",
        platform.python_version(),
        np.__version__,
        sklearn.__version__,
    )
    log.info("config: seed=%d n_splits=%d img_size=%s", SEED, N_SPLITS, IMG_SIZE)

    paths, y = load_dataset(split)
    counts = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    log.info("split=%s: %d images, class counts: %s", split, len(paths), counts)

    t0 = time.perf_counter()
    X = extract_all(list(paths))
    log.info(
        "features: shape=%s dtype=%s | %.1fs (cached after first run)",
        X.shape,
        X.dtype,
        time.perf_counter() - t0,
    )
    if not np.isfinite(X).all():
        log.warning(
            "feature matrix contains NaN/inf values (%d)", (~np.isfinite(X)).sum()
        )

    pipeline = build_pipeline()
    log.info(
        "pipeline: %s",
        " -> ".join(f"{n}={type(s).__name__}" for n, s in pipeline.steps),
    )
    log.info("classifier params: %s", pipeline.named_steps["clf"].get_params())

    if not final:
        groups = get_groups(paths)
        oof_pred, fold_scores = cross_validate(pipeline, X, y, groups)
        write_report(y, oof_pred, fold_scores, RESULTS_DIR / run_name)

    t0 = time.perf_counter()
    pipeline.fit(X, y)
    log.info("final fit on %d samples | %.1fs", len(y), time.perf_counter() - t0)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    log.info(
        "saved model (%s) -> %s (%.2f MB)",
        "ALL data" if final else "train split only",
        MODEL_PATH,
        MODEL_PATH.stat().st_size / 1e6,
    )
    log.info("=== done in %.1fs ===", time.perf_counter() - t_start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="result_2", help="subfolder under results/")
    ap.add_argument(
        "--final",
        action="store_true",
        help="refit on ALL data (train+holdout) and skip CV; use for the submission model",
    )
    ap.add_argument("--verbose", action="store_true", help="DEBUG-level logging")
    args = ap.parse_args()

    log_name = "train_final.log" if args.final else "train.log"
    setup_logging(
        RESULTS_DIR / args.run_name / log_name,
        logging.DEBUG if args.verbose else logging.INFO,
    )
    main(args.run_name, args.final)
