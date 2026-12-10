"""
evaluate_splits.py — Evaluate the pipeline across 10 random physical-sign splits
(80% train signs -> fit model -> test on 20% unseen held-out signs).

Zero leakage: all 30 frames and augmented copies of a physical sign stay on the same side.
Does NOT touch model.joblib.

Usage:
    python evaluate_splits.py
    python evaluate_splits.py --data ../images/training_set --n-splits 10
    python evaluate_splits.py --test-size 0.2
"""

import argparse
import json
import pathlib
import re
import shutil
import sys
import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pipeline.config import CLASS_NAMES  # noqa: E402
from pipeline.data import load_training_set  # noqa: E402
from train import fit_model, training_rows  # noqa: E402

DEFAULT_DATA = HERE.parent / "images" / "training_set"
DEFAULT_OUT_DIR = HERE.parent / "eval_splits"
DEFAULT_SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]

CLASS_SHORT = {0: "20", 1: "30", 2: "NoTruck", 3: "Priority", 4: "Straight"}
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_USE_COLOR = sys.stdout.isatty()


def _c(text, code):
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else str(text)


def _f1_color(val: float, text: str) -> str:
    if val >= 0.99:
        return _c(text, "1;92")
    if val >= 0.97:
        return _c(text, "32")
    if val >= 0.95:
        return _c(text, "1;33")
    if val >= 0.90:
        return _c(text, "1;35")
    return _c(text, "1;91")


class _TeeStdout:
    def __init__(self, stream):
        self._stream = stream
        self._lines = []

    def write(self, data):
        self._stream.write(data)
        self._lines.append(ANSI_RE.sub("", data))

    def flush(self):
        self._stream.flush()

    def isatty(self):
        return self._stream.isatty()

    def getvalue(self):
        return "".join(self._lines)


def top_confusion(cm):
    best = (0, -1, -1)
    for t in range(5):
        for p in range(5):
            if t != p and cm[t][p] > best[0]:
                best = (cm[t][p], t, p)
    return best


def main():
    ap = argparse.ArgumentParser(description="Evaluate pipeline across 10 random physical-sign splits.")
    ap.add_argument("--data", type=pathlib.Path, default=DEFAULT_DATA)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = ap.parse_args()

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    tee = _TeeStdout(sys.stdout)
    sys.stdout = tee

    print(f"Loading training set once from: {args.data}")
    images, y, groups, names = load_training_set(args.data)
    tracks, first = np.unique(groups, return_index=True)
    print(f"Loaded {len(images)} images ({len(tracks)} physical signs). Running {len(args.seeds)} splits...\n")

    results = []
    total_cm = np.zeros((5, 5), dtype=int)

    for idx, seed in enumerate(args.seeds, 1):
        t0 = time.time()
        train_tracks, test_tracks = train_test_split(
            tracks, test_size=args.test_size, stratify=y[first], random_state=seed
        )
        tr = np.flatnonzero(np.isin(groups, train_tracks))
        te = np.flatnonzero(np.isin(groups, test_tracks))
        assert not set(groups[tr]) & set(groups[te])

        train_images = [images[i] for i in tr]
        train_y, train_groups = y[tr], groups[tr]

        X1, X2, _, Y, G = training_rows(train_images, train_y, train_groups)
        assert not set(G) & set(test_tracks)

        model = fit_model(X1, X2, Y, G, train_y, train_groups)
        test_pred = model.predict([images[i] for i in te])
        test_y = y[te]

        cm = confusion_matrix(test_y, test_pred, labels=list(range(5)))
        total_cm += cm
        acc = float(accuracy_score(test_y, test_pred))
        wf1 = float(f1_score(test_y, test_pred, average="weighted", zero_division=0))
        mf1 = float(f1_score(test_y, test_pred, average="macro", zero_division=0))
        errs = int(np.count_nonzero(test_y != test_pred))
        cnt, ct, cp = top_confusion(cm.tolist())
        top_str = f"{CLASS_SHORT[ct]}->{CLASS_SHORT[cp]}({cnt})" if cnt > 0 else "none"
        elapsed = time.time() - t0

        results.append(
            {
                "split": idx,
                "seed": seed,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "errors": errs,
                "accuracy": acc,
                "weighted_f1": wf1,
                "macro_f1": mf1,
                "top_confusion": top_str,
                "seconds": elapsed,
                "confusion_matrix": cm.tolist(),
            }
        )

        print(
            f"{_c(f'[{idx:2d}/{len(args.seeds)}]', '36')} seed={seed:<4d} | "
            f"W-F1 {_f1_color(wf1, f'{wf1:.4f}')} | M-F1 {_f1_color(mf1, f'{mf1:.4f}')} | "
            f"Acc {_f1_color(acc, f'{acc * 100:6.2f}%')} | Err {errs:3d}/{len(te)} | "
            f"Top: {top_str:<16s} {_c(f'({elapsed:.0f}s)', '2')}",
            flush=True,
        )

    # Aggregate summary
    accs = [r["accuracy"] for r in results]
    wf1s = [r["weighted_f1"] for r in results]
    mf1s = [r["macro_f1"] for r in results]
    errs = [r["errors"] for r in results]

    print(f"\n{_c('=' * 92, '36')}")
    print(_c(f"  {len(results)}-SPLIT EVALUATION SUMMARY (20% unseen physical signs per split)", "1;36"))
    print(_c("=" * 92, "36"))
    hdr = f"{'Split':<12s} {'Test N':>7s} {'Err':>5s} {'W-F1':>8s} {'M-F1':>8s} {'Acc%':>8s} {'Top Confusion':>18s}"
    print(_c(hdr, "1"))
    print(_c("-" * len(hdr), "2"))
    for r in results:
        wf1_s = _f1_color(r["weighted_f1"], f"{r['weighted_f1']:8.4f}")
        mf1_s = _f1_color(r["macro_f1"], f"{r['macro_f1']:8.4f}")
        acc_s = _f1_color(r["accuracy"], f"{r['accuracy'] * 100:7.2f}%")
        print(f"seed {r['seed']:<7d} {r['n_test']:7d} {r['errors']:5d} {wf1_s} {mf1_s} {acc_s} {r['top_confusion']:>18s}")
    print(_c("-" * len(hdr), "2"))
    mean_wf1, std_wf1 = float(np.mean(wf1s)), float(np.std(wf1s))
    mean_mf1, std_mf1 = float(np.mean(mf1s)), float(np.std(mf1s))
    mean_acc, std_acc = float(np.mean(accs)), float(np.std(accs))
    mean_err, std_err = float(np.mean(errs)), float(np.std(errs))

    print(
        f"{_c('MEAN', '1;37'):<12s} {'':>7s} {mean_err:5.1f} "
        f"{_f1_color(mean_wf1, f'{mean_wf1:8.4f}')} "
        f"{_f1_color(mean_mf1, f'{mean_mf1:8.4f}')} "
        f"{_f1_color(mean_acc, f'{mean_acc * 100:7.2f}%')}"
    )
    print(f"{'STD':<12s} {'':>7s} {std_err:5.1f} {std_wf1:8.4f} {std_mf1:8.4f} {std_acc * 100:7.2f}%")
    print(f"{'MIN / MAX':<12s} {'':>7s} {min(errs)}/{max(errs):<3d} {min(wf1s):.4f}/{max(wf1s):.4f}  M-F1 {min(mf1s):.4f}/{max(mf1s):.4f}")

    # Top confusions summed across all 10 splits
    pairs = sorted(((int(total_cm[t][p]), t, p) for t in range(5) for p in range(5) if t != p and total_cm[t][p] > 0), reverse=True)
    print(f"\n{_c('  Summed Confusions Across All Splits:', '1;33')} ({sum(errs)} total errors)")
    for cnt, t, p in pairs[:5]:
        print(f"    - {t} ({CLASS_NAMES[t]}) --> {p} ({CLASS_NAMES[p]}): {cnt} errors")

    summary_json = args.out_dir / "splits_summary.json"
    summary_json.write_text(
        json.dumps(
            {
                "elapsed_seconds": time.time() - t_start,
                "mean_weighted_f1": mean_wf1,
                "std_weighted_f1": std_wf1,
                "mean_macro_f1": mean_mf1,
                "std_macro_f1": std_mf1,
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "mean_errors": mean_err,
                "total_errors": int(sum(errs)),
                "summed_confusion_matrix": total_cm.tolist(),
                "splits": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary_txt = args.out_dir / "summary.txt"
    print(f"\nDone in {time.time() - t_start:.1f}s.")
    print(f"  Summary Text: {summary_txt}")
    print(f"  Summary JSON: {summary_json}")

    summary_txt.write_text(tee.getvalue(), encoding="utf-8")
    sys.stdout = tee._stream


if __name__ == "__main__":
    main()
