"""
eval_ta_style.py — Evaluate all saved .joblib models on images/ta_style/
(automatically matching 6,000-dim vs 8,016-dim Stage 2 features per model).

Saves results to:
  ../last/ta_style_summary.txt
  ../last/ta_style_results.json
"""

import json
import pathlib
import sys
import time

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from pipeline.config import CROP, PAIR  # noqa: E402
from pipeline.features import (  # noqa: E402
    _hog,
    aligned_left_digit,
    digit_features,
    stage1_features,
    stage2_features,
)
from pipeline.images import decode_image  # noqa: E402

TA_DIR = ROOT / "images" / "ta_style"
OUT_JSON = ROOT / "last" / "ta_style_results.json"
OUT_TXT = ROOT / "last" / "ta_style_summary.txt"

MODELS = [
    ("1_original_HEAD", ROOT / "history" / "model_1_no_change.joblib"),
    ("2_balanced_20_30", ROOT / "history" / "model_2_balance_20_30.joblib"),
    ("3_model4_feat_w3", ROOT / "history" / "model4_add_feasures_fix_weight.joblib"),
    ("4_rain_plus_features_FINAL", HERE / "model.joblib"),
]

_OLD_HOG_ANCHOR = _hog((24, 32), cell=4, bins=9)  # 1,260 (original 6,000-dim Stage 2)


def stage2_features_old(img, crop=CROP):
    aligned = aligned_left_digit(img, crop)
    thumb = cv2.resize(aligned, (12, 16), interpolation=cv2.INTER_AREA)
    return np.concatenate(
        [
            digit_features(img, crop),
            _OLD_HOG_ANCHOR.compute(np.uint8(aligned * 255)).ravel(),
            thumb.ravel(),
            thumb.reshape(16, 3, 4).mean(axis=2).ravel(),
            thumb.reshape(4, 4, 12).mean(axis=1).ravel(),
            thumb.ravel(),
        ]
    ).astype(np.float32)


def load_ta_style():
    paths, labels = [], []
    for c in range(5):
        cdir = TA_DIR / str(c)
        if not cdir.is_dir():
            continue
        for p in sorted(cdir.iterdir()):
            if p.is_file() and p.suffix.lower() == ".png":
                paths.append(p)
                labels.append(c)
    images = Parallel(n_jobs=8, backend="threading")(
        delayed(lambda p: decode_image(p.read_bytes()))(p) for p in paths
    )
    return paths, images, np.array(labels, dtype=int)


def main():
    t0 = time.time()
    print(f"Loading ta_style dataset from {TA_DIR} ...")
    paths, images, y_true = load_ta_style()
    print(f"Loaded {len(images)} images. Extracting Stage 1 features once...")
    X1 = np.stack(Parallel(n_jobs=8, backend="threading")(delayed(stage1_features)(im) for im in images))
    X2_old_cache = {}
    X2_new_cache = {}

    def get_X2(rows, use_new):
        cache = X2_new_cache if use_new else X2_old_cache
        fn = stage2_features if use_new else stage2_features_old
        missing = [int(i) for i in rows if int(i) not in cache]
        if missing:
            feats = Parallel(n_jobs=8, backend="threading")(delayed(fn)(images[i]) for i in missing)
            for i, f in zip(missing, feats):
                cache[i] = f
        return np.stack([cache[int(i)] for i in rows])

    lines = [
        f"TA-Style Test Evaluation ({len(images)} images)",
        "=" * 102,
        f"{'Model':<30s} {'Err':>5s} {'W-F1':>8s} {'M-F1':>8s} {'Acc%':>8s} {'S2 +/-':>10s} {'20->30':>7s} {'30->20':>7s}",
        "-" * 102,
    ]
    results = {}

    for name, mpath in MODELS:
        if not mpath.exists():
            print(f"Skipping missing model: {mpath}")
            continue
        model = joblib.load(mpath)
        n_s2_in = int(model.stage2[0].n_features_in_)
        use_new = n_s2_in > 6000

        s1_pred = model.stage1.predict(X1).astype(int)
        y_pred = s1_pred.copy()
        routed = np.flatnonzero(np.isin(s1_pred, PAIR))
        if len(routed):
            X2_r = get_X2(routed, use_new)
            is30 = model.combiner.predict(model.pair_scores(X1[routed], X2_r))
            y_pred[routed] = np.where(is30 == 1, PAIR[1], PAIR[0])

        cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
        errs = int(np.count_nonzero(y_true != y_pred))
        acc = float(accuracy_score(y_true, y_pred))
        wf1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
        mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        s1_w = y_true != s1_pred
        s2_w = y_true != y_pred
        s2_fix = int(np.count_nonzero(s1_w & ~s2_w))
        s2_brk = int(np.count_nonzero(~s1_w & s2_w))
        e20_30 = int(cm[0][1])
        e30_20 = int(cm[1][0])

        row = (
            f"{name:<30s} {errs:5d} {wf1:8.4f} {mf1:8.4f} {acc * 100:7.2f}% "
            f"{f'+{s2_fix}/-{s2_brk}':>10s} {e20_30:7d} {e30_20:7d}"
        )
        lines.append(row)
        results[name] = {
            "model_path": str(mpath),
            "n_images": len(images),
            "errors": errs,
            "accuracy": acc,
            "weighted_f1": wf1,
            "macro_f1": mf1,
            "stage2_fixed": s2_fix,
            "stage2_broke": s2_brk,
            "err_20_to_30": e20_30,
            "err_30_to_20": e30_20,
            "confusion_matrix": cm.tolist(),
        }

    lines.append("=" * 102)
    lines.append(f"Done in {time.time() - t0:.1f}s.")
    summary_text = "\n".join(lines) + "\n"
    print("\n" + summary_text)

    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)
    OUT_TXT.write_text(summary_text, encoding="utf-8")
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_TXT}\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
