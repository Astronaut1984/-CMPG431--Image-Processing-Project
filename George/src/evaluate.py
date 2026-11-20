"""Cross-validation loop and report writing."""

import logging
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import CLASS_NAMES, N_SPLITS, SEED

log = logging.getLogger(__name__)


def make_splitter(groups=None):
    if groups is None:
        return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    return StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)


def cross_validate(pipeline, X, y, groups=None):
    """Return out-of-fold predictions and per-fold weighted F1 scores."""
    splitter = make_splitter(groups)
    log.info(
        "CV: %s, %d folds, seed=%d, group-aware=%s",
        type(splitter).__name__,
        N_SPLITS,
        SEED,
        groups is not None,
    )

    oof_pred = np.empty_like(y)
    fold_scores = []

    for fold, (tr, va) in enumerate(splitter.split(X, y, groups), 1):
        t0 = time.perf_counter()
        model = clone(pipeline)  # fresh, unfitted copy per fold
        # TODO (if augmenting): augment ONLY the training part here,
        #   e.g. X_tr, y_tr = augment(X[tr], y[tr]); never touch X[va].
        model.fit(X[tr], y[tr])
        oof_pred[va] = model.predict(X[va])

        score = f1_score(y[va], oof_pred[va], average="weighted")
        fold_scores.append(score)
        log.info(
            "fold %d/%d | train=%d val=%d | weighted F1=%.4f | %.1fs",
            fold,
            N_SPLITS,
            len(tr),
            len(va),
            score,
            time.perf_counter() - t0,
        )
        log.debug(
            "fold %d val class counts: %s",
            fold,
            dict(zip(*np.unique(y[va], return_counts=True))),
        )

    fold_scores = np.array(fold_scores)
    log.info(
        "CV weighted F1: mean=%.4f std=%.4f (min %.4f, max %.4f)",
        fold_scores.mean(),
        fold_scores.std(),
        fold_scores.min(),
        fold_scores.max(),
    )
    return oof_pred, fold_scores


def write_report(y, oof_pred, fold_scores, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = sorted(CLASS_NAMES)
    names = [CLASS_NAMES[i] for i in labels]

    overall = f1_score(y, oof_pred, average="weighted")
    cm = confusion_matrix(y, oof_pred, labels=labels)
    per_class = classification_report(
        y, oof_pred, labels=labels, target_names=names, digits=4, zero_division=0
    )

    text = (
        f"Weighted F1 (out-of-fold): {overall:.4f}\n"
        f"Per-fold: {np.round(fold_scores, 4).tolist()} "
        f"(mean {fold_scores.mean():.4f}, std {fold_scores.std():.4f})\n\n"
        f"Per-class report:\n{per_class}\n"
        f"Confusion matrix (rows=true, cols=pred):\n{cm}\n"
    )
    (out_dir / "report.txt").write_text(text, encoding="utf-8")
    log.info("out-of-fold weighted F1 = %.4f", overall)
    log.info("report written to %s\n%s", out_dir / "report.txt", text)
