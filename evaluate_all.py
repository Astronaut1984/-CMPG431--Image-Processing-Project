"""
evaluate_all.py — Evaluate the traffic-sign model across all test suites and produce:
  1. Compact, readable terminal summary + Top Weaknesses breakdown
  2. Interactive HTML dashboard (results/eval_report/dashboard.html) with color-coded
     metrics, expandable confusion matrices, per-class F1 bars, and embedded error grids
  3. Organized error-grid PNGs (results/eval_report/wrong_sheets/<suite>/)
  4. Markdown report (report.md), full misclassified list (wrong_images.csv), and summary.json

Usage:
    python evaluate_all.py
    python evaluate_all.py --suites amir_test outside_tests
    python evaluate_all.py --verbose                  # also print every confusion matrix in terminal
    python evaluate_all.py --max-pages 0              # render all pages even for 1000+ error sets
"""

import argparse
import csv
import html
import json
import pathlib
import re
import shutil
import sys
import time

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pipeline.config import CLASS_NAMES, PAIR  # noqa: E402
from pipeline.features import stage1_features, stage2_features  # noqa: E402
from pipeline.images import decode_image  # noqa: E402

DEFAULT_IMAGES_ROOT = HERE.parent / "images"
DEFAULT_OUT_DIR = HERE.parent / "eval_report"

# ANSI terminal colors (auto-disabled when redirected to a file)
_USE_COLOR = sys.stdout.isatty()


def _c(text, code):
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else str(text)


def _acc_color(acc: float, text: str) -> str:
    pct = acc * 100
    return _c(text, "1;92" if pct >= 99.0 else ("32" if pct >= 97.0 else ("1;33" if pct >= 95.0 else ("1;35" if pct >= 90.0 else "1;91"))))


def _f1_color(val: float, text: str) -> str:
    if val >= 0.99:
        return _c(text, "1;92")   # bright green
    if val >= 0.97:
        return _c(text, "32")     # green
    if val >= 0.95:
        return _c(text, "1;33")   # yellow
    if val >= 0.90:
        return _c(text, "1;35")   # magenta/orange
    return _c(text, "1;91")       # bright red


def _s2_color(fixed: int, broke: int, width: int = 0) -> str:
    raw = f"+{fixed}/-{broke}"
    pad = " " * max(0, width - len(raw))
    if not _USE_COLOR:
        return pad + raw
    return f"{pad}\033[32m+{fixed}\033[0m/\033[31m-{broke}\033[0m"

# =============================================================================
# TEST CONTROLS — Set any folder to True (run) or False (skip)
# =============================================================================
ENABLED_TESTS = {
    # --- Suite 1: gtsrb_original_train ---
    "gtsrb_original_train": False,

    # --- Suite 2: outside_tests ---
    "outside_tests/clean": True,
    "outside_tests/damaged": True,
    "outside_tests/by_kind/disc_medium": True,
    "outside_tests/by_kind/disc_high": True,
    "outside_tests/by_kind/disc_extreme": False,
    "outside_tests/by_kind/polygon_medium": True,
    "outside_tests/by_kind/polygon_high": True,
    "outside_tests/by_kind/polygon_extreme": False,
    "outside_tests/by_kind/rain_medium": True,
    "outside_tests/by_kind/rain_high": True,
    "outside_tests/by_kind/rain_extreme": False,
    "outside_tests/corner/corner_mild/clean": False,
    "outside_tests/corner/corner_mild/damaged": False,
    "outside_tests/corner/corner_strong/clean": False,
    "outside_tests/corner/corner_strong/damaged": False,

    # --- Suite 3: amir_test ---
    "amir_test/01_hard_unseen": False,
    "amir_test/02_extreme_hard": False,
    "amir_test/03_held_out_clean": False,
    "amir_test/04_held_out_degraded": False,
    "amir_test/05_gtsrb_4000_stress": False,
    "amir_test/gtsrb_official_test_2250": False,

    # --- Suite 4: ta_style ---
    "ta_style": True,
}

CLASS_SHORT = {
    0: "20",
    1: "30",
    2: "NoTruck",
    3: "Priority",
    4: "Straight",
}
AMIR_LABEL_RE = re.compile(r"^C([0-4])_")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class _TeeStdout:
    """Mirror stdout to an in-memory plain-text log (ANSI codes stripped)."""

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


def _load_one(path: pathlib.Path):
    img = decode_image(path.read_bytes())
    if img is None:
        raise ValueError(f"Unreadable image: {path}")
    return img


def load_class_subfolders(dataset_dir: pathlib.Path):
    """Load images from <dataset_dir>/{0,1,2,3,4}/*.png."""
    paths, labels = [], []
    for c in range(5):
        cdir = dataset_dir / str(c)
        if not cdir.is_dir():
            continue
        for p in sorted(cdir.iterdir()):
            if p.is_file() and p.suffix.lower() == ".png":
                paths.append(p)
                labels.append(c)
    return paths, np.array(labels, dtype=int)


def load_amir_folder(dataset_dir: pathlib.Path):
    """Load images from <dataset_dir>/C<label>_*.png."""
    paths, labels = [], []
    for p in sorted(dataset_dir.iterdir()):
        if not (p.is_file() and p.suffix.lower() == ".png"):
            continue
        m = AMIR_LABEL_RE.match(p.name)
        if not m:
            continue
        paths.append(p)
        labels.append(int(m.group(1)))
    return paths, np.array(labels, dtype=int)


def _is_enabled(suite: str, name: str) -> bool:
    key = suite if suite == name else f"{suite}/{name}"
    return ENABLED_TESTS.get(key, True)


def discover_datasets(images_root: pathlib.Path, selected_suites):
    """Return list of (suite_name, dataset_name, loader_fn, dataset_path) filtered by ENABLED_TESTS."""
    datasets = []

    if "gtsrb_original_train" in selected_suites and _is_enabled("gtsrb_original_train", "gtsrb_original_train"):
        d = images_root / "gtsrb_original_train"
        if d.is_dir():
            datasets.append(("gtsrb_original_train", "gtsrb_original_train", load_class_subfolders, d))

    if "outside_tests" in selected_suites:
        root = images_root / "outside_tests"
        if root.is_dir():
            for name in ("clean", "damaged"):
                d = root / name
                if d.is_dir() and _is_enabled("outside_tests", name):
                    datasets.append(("outside_tests", name, load_class_subfolders, d))
            by_kind = root / "by_kind"
            if by_kind.is_dir():
                for d in sorted(by_kind.iterdir()):
                    name = f"by_kind/{d.name}"
                    if d.is_dir() and any((d / str(c)).is_dir() for c in range(5)) and _is_enabled("outside_tests", name):
                        datasets.append(("outside_tests", name, load_class_subfolders, d))
            corner = root / "corner"
            if corner.is_dir():
                for strength in sorted(corner.iterdir()):
                    if not strength.is_dir():
                        continue
                    for variant in sorted(strength.iterdir()):
                        name = f"corner/{strength.name}/{variant.name}"
                        if variant.is_dir() and any((variant / str(c)).is_dir() for c in range(5)) and _is_enabled("outside_tests", name):
                            datasets.append(("outside_tests", name, load_class_subfolders, variant))

    if "amir_test" in selected_suites:
        root = images_root / "amir_test"
        if root.is_dir():
            for d in sorted(root.iterdir()):
                if d.is_dir() and _is_enabled("amir_test", d.name):
                    datasets.append(("amir_test", d.name, load_amir_folder, d))

    if "ta_style" in selected_suites and _is_enabled("ta_style", "ta_style"):
        d = images_root / "ta_style"
        if d.is_dir():
            datasets.append(("ta_style", "ta_style", load_class_subfolders, d))

    return datasets


def save_error_sheets(
    out_dir: pathlib.Path,
    suite: str,
    dataset: str,
    m: dict,
    wrong_items: list,
    max_per_page: int = 48,
    max_pages: int = 2,
):
    """Render misclassified images as clean grid PNGs organized by suite subfolder."""
    if not wrong_items:
        return []

    sheets_dir = out_dir / "wrong_sheets" / suite
    sheets_dir.mkdir(parents=True, exist_ok=True)
    safe_name = dataset.replace("/", "__")

    n_total = len(wrong_items)
    total_pages = (n_total + max_per_page - 1) // max_per_page
    pages_to_render = total_pages if max_pages <= 0 else min(total_pages, max_pages)
    saved_rel_paths = []

    img_size = 160
    footer_h = 56
    card_w = img_size
    card_h = img_size + footer_h
    gap = 12
    pad = 14
    header_h = 46
    font = cv2.FONT_HERSHEY_SIMPLEX

    for page in range(pages_to_render):
        chunk = wrong_items[page * max_per_page : (page + 1) * max_per_page]
        cols = 4 if len(chunk) <= 16 else (6 if len(chunk) <= 36 else 8)
        cols = min(cols, max(1, len(chunk)))
        rows = (len(chunk) + cols - 1) // cols

        canvas_w = pad * 2 + cols * card_w + (cols - 1) * gap
        canvas_h = header_h + pad * 2 + rows * card_h + (rows - 1) * gap

        canvas = np.full((canvas_h, canvas_w, 3), (242, 242, 242), dtype=np.uint8)
        canvas[:header_h, :] = (40, 42, 46)

        page_tag = f"  |  Page {page + 1}/{total_pages}" if total_pages > 1 else ""
        title = f"{dataset}  |  Misclassified: {m['errors']}/{m['n_images']}  |  Accuracy: {m['accuracy'] * 100:.2f}%{page_tag}"
        cv2.putText(canvas, title, (pad, 30), font, 0.56, (240, 240, 240), 1, cv2.LINE_AA)

        for idx, (path, yt, yp) in enumerate(chunk):
            r, c = divmod(idx, cols)
            x0 = pad + c * (card_w + gap)
            y0 = header_h + pad + r * (card_h + gap)

            canvas[y0 : y0 + card_h, x0 : x0 + card_w] = (255, 255, 255)
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w - 1, y0 + card_h - 1), (220, 220, 220), 1)

            im = _load_one(path)
            interp = cv2.INTER_AREA if min(im.shape[:2]) >= img_size else cv2.INTER_CUBIC
            thumb = cv2.resize(im, (img_size, img_size), interpolation=interp)
            canvas[y0 : y0 + img_size, x0 : x0 + img_size] = thumb

            fname = path.name if len(path.name) <= 22 else path.name[:19] + "..."
            ty = y0 + img_size + 16
            cv2.putText(canvas, fname, (x0 + 6, ty), font, 0.40, (40, 40, 40), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"T: {yt} ({CLASS_SHORT[yt]})", (x0 + 6, ty + 17), font, 0.42, (45, 145, 55), 1, cv2.LINE_AA)
            cv2.putText(canvas, f"P: {yp} ({CLASS_SHORT[yp]})", (x0 + 6, ty + 34), font, 0.42, (50, 50, 210), 1, cv2.LINE_AA)

        suffix = f"_p{page + 1}" if total_pages > 1 else ""
        out_file = sheets_dir / f"{safe_name}{suffix}.png"
        cv2.imwrite(str(out_file), canvas)
        saved_rel_paths.append(str(out_file.relative_to(out_dir)))

    return saved_rel_paths


def predict_with_stages(model, paths, n_jobs=8):
    """Run Stage 1 and Stage 2 in parallel, returning (stage1_preds, final_preds)."""
    images = Parallel(n_jobs=n_jobs, backend="threading")(delayed(_load_one)(p) for p in paths)
    X1 = np.stack(Parallel(n_jobs=n_jobs, backend="threading")(delayed(stage1_features)(im) for im in images))

    s1_pred = model.stage1.predict(X1).astype(int)
    final_pred = s1_pred.copy()

    routed = np.flatnonzero(np.isin(s1_pred, PAIR))
    if len(routed):
        X2 = np.stack(
            Parallel(n_jobs=n_jobs, backend="threading")(delayed(stage2_features)(images[i]) for i in routed)
        )
        is30 = model.combiner.predict(model.pair_scores(X1[routed], X2))
        final_pred[routed] = np.where(is30 == 1, PAIR[1], PAIR[0])

    return s1_pred, final_pred


def top_confusion_pair(cm):
    best = (0, -1, -1)
    for t in range(5):
        for p in range(5):
            if t != p and cm[t][p] > best[0]:
                best = (cm[t][p], t, p)
    return best


def compute_metrics(y_true, s1_pred, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    report = classification_report(y_true, y_pred, labels=list(range(5)), output_dict=True, zero_division=0)
    errors = int(np.count_nonzero(y_true != y_pred))

    s1_wrong = y_true != s1_pred
    s2_wrong = y_true != y_pred
    s2_fixed = int(np.count_nonzero(s1_wrong & ~s2_wrong))
    s2_broke = int(np.count_nonzero(~s1_wrong & s2_wrong))
    s1_errors = int(np.count_nonzero(s1_wrong))

    worst_cls = min(
        (c for c in range(5) if report[str(c)]["support"] > 0),
        key=lambda c: report[str(c)]["f1-score"],
        default=0,
    )
    cnt, ct, cp = top_confusion_pair(cm.tolist())

    return {
        "n_images": int(len(y_true)),
        "errors": errors,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "stage1_errors": s1_errors,
        "stage2_fixed": s2_fixed,
        "stage2_broke": s2_broke,
        "worst_class": int(worst_cls),
        "worst_class_f1": float(report[str(worst_cls)]["f1-score"]),
        "top_confusion": {"count": int(cnt), "true": int(ct), "pred": int(cp)} if cnt > 0 else None,
        "confusion_matrix": cm.tolist(),
        "per_class": {
            str(c): {
                "name": CLASS_NAMES[c],
                "precision": float(report[str(c)]["precision"]),
                "recall": float(report[str(c)]["recall"]),
                "f1": float(report[str(c)]["f1-score"]),
                "support": int(report[str(c)]["support"]),
            }
            for c in range(5)
        },
    }


def format_confusion_matrix_text(cm):
    header = "True \\ Pred | " + " | ".join(f"{c}:{CLASS_SHORT[c]:>8s}" for c in range(5)) + " | Total"
    sep = "-" * len(header)
    lines = [header, sep]
    for c in range(5):
        row = cm[c]
        row_str = " | ".join(f"{v:10d}" for v in row)
        lines.append(f"  {c}:{CLASS_SHORT[c]:<8s}| {row_str} | {sum(row):5d}")
    return "\n".join(lines)


def format_confusion_matrix_md(cm):
    lines = [
        "| True \\ Pred | 0 (20) | 1 (30) | 2 (NoTruck) | 3 (Priority) | 4 (Straight) | Total |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in range(5):
        row = cm[c]
        cells = " | ".join(f"**{v}**" if i == c else (f"{v}" if v > 0 else "·") for i, v in enumerate(row))
        lines.append(f"| **{c}: {CLASS_SHORT[c]}** | {cells} | {sum(row)} |")
    return "\n".join(lines)


def print_dataset_block(suite, name, m, elapsed):
    print(f"\n{'=' * 84}")
    print(f"[{suite}] {name}  ({m['n_images']} images, {elapsed:.1f}s)")
    print(f"{'=' * 84}")
    print(
        f"  Accuracy:    {m['accuracy'] * 100:6.2f}%  ({m['errors']} errors / {m['n_images']})\n"
        f"  Weighted F1: {m['weighted_f1']:.4f}   |  Macro F1: {m['macro_f1']:.4f}\n"
        f"  Stage 1->2:  Stage1 errs={m['stage1_errors']}  ->  Final errs={m['errors']} "
        f"(Stage 2 fixed +{m['stage2_fixed']}, broke -{m['stage2_broke']})"
    )
    print("\n  Confusion Matrix:")
    for line in format_confusion_matrix_text(m["confusion_matrix"]).splitlines():
        print("    " + line)


def print_summary_table(title, rows):
    print(f"\n{_c('=' * 102, '36')}")
    print(_c(f"  {title}", "1;36"))
    print(_c("=" * 102, "36"))
    hdr = f"{'Dataset':<34s} {'N':>6s} {'Err':>5s} {'W-F1':>7s} {'M-F1':>7s} {'Acc%':>7s} {'S2 +/-':>9s} {'Top Confusion':>18s}"
    print(_c(hdr, "1"))
    print(_c("-" * len(hdr), "2"))
    for name, m in rows:
        is_total = name.startswith("TOTAL") or name == "GRAND TOTAL"
        wf1_str = _f1_color(m["weighted_f1"], f"{m['weighted_f1']:7.4f}")
        mf1_str = _f1_color(m["macro_f1"], f"{m['macro_f1']:7.4f}")
        acc_str = _acc_color(m["accuracy"], f"{m['accuracy'] * 100:6.2f}%")
        err_str = _c(f"{m['errors']:5d}", "31" if m["errors"] > 0 else "32")
        s2_str = _s2_color(m["stage2_fixed"], m["stage2_broke"], width=9)
        tc = m["top_confusion"]
        top_str = f"{CLASS_SHORT[tc['true']]}->{CLASS_SHORT[tc['pred']]} ({tc['count']})" if tc else "none"
        name_str = _c(f"{name:<34s}", "1;37") if is_total else f"{name:<34s}"
        if is_total:
            print(_c("-" * len(hdr), "2"))
        print(
            f"{name_str} {m['n_images']:6d} {err_str} {wf1_str} "
            f"{mf1_str} {acc_str} {s2_str} {top_str:>18s}"
        )


def print_weakness_highlights(suite_results, overall_m):
    flat = [(suite, name, m) for suite, items in suite_results.items() for name, m in items]
    worst_ds = sorted(flat, key=lambda x: x[2]["macro_f1"])[:5]

    cm = overall_m["confusion_matrix"]
    pairs = []
    for t in range(5):
        for p in range(5):
            if t != p and cm[t][p] > 0:
                pairs.append((cm[t][p], t, p))
    pairs.sort(reverse=True)

    print(f"\n{_c('=' * 102, '33')}")
    print(_c("  WEAKNESS HIGHLIGHTS (Sorted by Macro F1)", "1;33"))
    print(_c("=" * 102, "33"))
    print(_c("  Hardest Datasets (Lowest Macro F1):", "1"))
    for suite, name, m in worst_ds:
        mf1_str = _f1_color(m["macro_f1"], f"{m['macro_f1']:.4f}")
        wf1_str = _f1_color(m["weighted_f1"], f"{m['weighted_f1']:.4f}")
        print(
            f"    - {suite}/{name:<30s}  M-F1 {mf1_str}  W-F1 {wf1_str}  "
            f"({m['errors']}/{m['n_images']} errors, Acc {m['accuracy'] * 100:.2f}%)"
        )
    print(_c("\n  Most Common Confusions (Across All Suites):", "1"))
    for cnt, t, p in pairs[:5]:
        pct = cnt / max(1, overall_m["errors"]) * 100
        print(
            f"    - {_c(f'{t} ({CLASS_NAMES[t]})', '32')}  -->  {_c(f'{p} ({CLASS_NAMES[p]})', '31')}:  "
            f"{_c(f'{cnt:,} errors', '1')} ({pct:.1f}% of all errors)"
        )
    net = overall_m["stage2_fixed"] - overall_m["stage2_broke"]
    net_str = _c(f"{net:+,}", "1;32" if net >= 0 else "1;31")
    fixed_str = _c(f"+{overall_m['stage2_fixed']:,}", "32")
    broke_str = _c(f"-{overall_m['stage2_broke']:,}", "31")
    print(
        f"\n  {_c('Stage 2 (Inside Model) Net Impact:', '1')} "
        f"fixed {fixed_str}, broke {broke_str} (net {net_str} errors)"
    )


def write_markdown_report(out_path: pathlib.Path, suite_results, suite_aggregates, overall_m, wrong_rows):
    lines = [
        "# Model Evaluation Report",
        "",
        f"- **Total images:** {overall_m['n_images']:,} | **Errors:** {overall_m['errors']:,}",
        f"- **Overall Accuracy:** {overall_m['accuracy'] * 100:.2f}% | **Weighted F1:** {overall_m['weighted_f1']:.4f} | **Macro F1:** {overall_m['macro_f1']:.4f}",
        f"- **Stage 2 Impact:** fixed **+{overall_m['stage2_fixed']}**, broke **-{overall_m['stage2_broke']}**",
        "",
        "## Suite Summaries",
        "",
        "| Suite | Images | Errors | Accuracy | Weighted F1 | Macro F1 | Stage 2 (+/-) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for suite, m in suite_aggregates.items():
        lines.append(
            f"| **{suite}** | {m['n_images']:,} | {m['errors']:,} | {m['accuracy'] * 100:.2f}% | "
            f"{m['weighted_f1']:.4f} | {m['macro_f1']:.4f} | +{m['stage2_fixed']} / -{m['stage2_broke']} |"
        )

    for suite, items in suite_results.items():
        if not items or suite not in suite_aggregates:
            continue
        lines.append("")
        lines.append(f"## Suite: `{suite}`")
        for name, m in items:
            lines.append("")
            lines.append(f"### `{name}` — Acc {m['accuracy'] * 100:.2f}% ({m['errors']}/{m['n_images']} errors)")
            lines.append(format_confusion_matrix_md(m["confusion_matrix"]))

    lines.append("")
    lines.append(f"Full misclassified list ({len(wrong_rows):,} rows): `wrong_images.csv`")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _acc_badge(acc):
    pct = acc * 100
    cls = "good" if pct >= 99.0 else ("warn" if pct >= 95.0 else "bad")
    return f'<span class="badge {cls}">{pct:.2f}%</span>'


def _cm_html(cm):
    rows_html = []
    for t in range(5):
        cells = [f"<th>{t}: {CLASS_SHORT[t]}</th>"]
        row_sum = sum(cm[t])
        for p in range(5):
            v = cm[t][p]
            if t == p:
                cells.append(f'<td class="diag">{v}</td>')
            elif v > 0:
                cells.append(f'<td class="err">{v}</td>')
            else:
                cells.append('<td class="zero">·</td>')
        cells.append(f'<td class="tot">{row_sum}</td>')
        rows_html.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<table class="cm"><thead><tr><th>True \\ Pred</th>'
        + "".join(f"<th>{c}: {CLASS_SHORT[c]}</th>" for c in range(5))
        + "<th>Total</th></tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table>"
    )


def _f1_badge(val):
    cls = "good" if val >= 0.99 else ("ok" if val >= 0.97 else ("warn" if val >= 0.95 else ("mid" if val >= 0.90 else "bad")))
    return f'<span class="badge {cls}">{val:.4f}</span>'


def write_html_dashboard(out_path: pathlib.Path, suite_results, suite_aggregates, overall_m, sheet_map):
    flat = [(suite, name, m) for suite, items in suite_results.items() for name, m in items]
    worst_ds = sorted(flat, key=lambda x: x[2]["macro_f1"])[:6]

    cm = overall_m["confusion_matrix"]
    pairs = sorted(((cm[t][p], t, p) for t in range(5) for p in range(5) if t != p and cm[t][p] > 0), reverse=True)[:6]

    worst_li = "".join(
        f"<li><strong>{html.escape(s)} / {html.escape(n)}</strong> — M-F1 {_f1_badge(m['macro_f1'])} "
        f"W-F1 {_f1_badge(m['weighted_f1'])} ({m['errors']}/{m['n_images']} errors, Acc {m['accuracy'] * 100:.2f}%)</li>"
        for s, n, m in worst_ds
    )
    pairs_li = "".join(
        f"<li><strong>{t} ({CLASS_SHORT[t]}) → {p} ({CLASS_SHORT[p]})</strong>: "
        f"{cnt:,} errors ({cnt / max(1, overall_m['errors']) * 100:.1f}%)</li>"
        for cnt, t, p in pairs
    )

    suite_sections = []
    for suite, items in suite_results.items():
        if not items or suite not in suite_aggregates:
            continue
        sm = suite_aggregates[suite]
        cards = []
        for name, m in items:
            key = f"{suite}/{name}"
            sheets = sheet_map.get(key, [])
            sheets_html = ""
            if sheets:
                imgs = "".join(
                    f'<a href="{html.escape(p)}" target="_blank"><img src="{html.escape(p)}" loading="lazy" alt="{html.escape(name)}"></a>'
                    for p in sheets
                )
                extra_note = (
                    f'<p class="note">Showing {len(sheets)} grid page(s). See <code>wrong_images.csv</code> for all {m["errors"]} errors.</p>'
                    if m["errors"] > len(sheets) * 48
                    else ""
                )
                sheets_html = f'<div class="sheets"><h4>Misclassified Images</h4>{extra_note}{imgs}</div>'
            else:
                sheets_html = '<p class="note">No misclassified images.</p>'

            pc_rows = "".join(
                f"<tr><td>{c}: {CLASS_NAMES[c]}</td><td>{m['per_class'][str(c)]['precision']:.4f}</td>"
                f"<td>{m['per_class'][str(c)]['recall']:.4f}</td><td><strong>{m['per_class'][str(c)]['f1']:.4f}</strong></td>"
                f"<td>{m['per_class'][str(c)]['support']}</td></tr>"
                for c in range(5)
            )
            tc = m["top_confusion"]
            tc_txt = f"{CLASS_SHORT[tc['true']]}→{CLASS_SHORT[tc['pred']]} ({tc['count']})" if tc else "none"
            cards.append(
                f"""
                <details class="ds-card">
                  <summary>
                    <span class="ds-name">{html.escape(name)}</span>
                    <span class="ds-meta">
                      {_acc_badge(m['accuracy'])}
                      <span>Err: <b>{m['errors']}</b>/{m['n_images']}</span>
                      <span>W-F1: <b>{m['weighted_f1']:.4f}</b></span>
                      <span>M-F1: <b>{m['macro_f1']:.4f}</b></span>
                      <span>S2: <b>+{m['stage2_fixed']}/-{m['stage2_broke']}</b></span>
                      <span>Top: <b>{tc_txt}</b></span>
                    </span>
                  </summary>
                  <div class="ds-body">
                    <div class="grid-2">
                      <div><h4>Confusion Matrix</h4>{_cm_html(m['confusion_matrix'])}</div>
                      <div><h4>Per-Class Metrics</h4>
                        <table class="pc"><thead><tr><th>Class</th><th>Prec</th><th>Rec</th><th>F1</th><th>Supp</th></tr></thead>
                        <tbody>{pc_rows}</tbody></table>
                      </div>
                    </div>
                    {sheets_html}
                  </div>
                </details>
                """
            )
        suite_sections.append(
            f"""
            <section class="suite">
              <div class="suite-hdr">
                <h2>{html.escape(suite)}</h2>
                <div>{_acc_badge(sm['accuracy'])} &nbsp; {sm['errors']:,} / {sm['n_images']:,} errors &nbsp;|&nbsp;
                W-F1 <b>{sm['weighted_f1']:.4f}</b> &nbsp;|&nbsp; M-F1 <b>{sm['macro_f1']:.4f}</b> &nbsp;|&nbsp;
                Stage 2: <b>+{sm['stage2_fixed']}/-{sm['stage2_broke']}</b></div>
              </div>
              {''.join(cards)}
            </section>
            """
        )

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Traffic Sign Model Evaluation</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f5f6f8; color: #222; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ margin: 0 0 16px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .kpi {{ background: #fff; border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  .kpi .lbl {{ font-size: 12px; color: #666; text-transform: uppercase; letter-spacing: .5px; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-bottom: 16px; }}
  .box {{ background: #fff; border-radius: 10px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  .box h3 {{ margin: 0 0 10px; font-size: 15px; }}
  .box ul {{ margin: 0; padding-left: 18px; line-height: 1.7; font-size: 14px; }}
  .suite {{ margin-top: 24px; }}
  .suite-hdr {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
                background: #282a2e; color: #f2f2f2; padding: 12px 16px; border-radius: 10px 10px 0 0; }}
  .suite-hdr h2 {{ margin: 0; font-size: 18px; }}
  .ds-card {{ background: #fff; border: 1px solid #e3e6ea; border-top: none; }}
  .ds-card:last-child {{ border-radius: 0 0 10px 10px; }}
  .ds-card summary {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
                      padding: 12px 16px; cursor: pointer; list-style: none; }}
  .ds-card summary:hover {{ background: #f8fafc; }}
  .ds-name {{ font-weight: 600; font-size: 15px; }}
  .ds-meta {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 13px; color: #444; align-items: center; }}
  .ds-body {{ padding: 16px; border-top: 1px solid #eef0f3; background: #fafbfc; }}
  .badge {{ padding: 2px 8px; border-radius: 12px; font-weight: 700; font-size: 12px; }}
  .badge.good {{ background: #dcfce7; color: #166534; }}
  .badge.ok {{ background: #e0f2fe; color: #075985; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; }}
  .badge.mid {{ background: #fae8ff; color: #86198f; }}
  .badge.bad {{ background: #fee2e2; color: #991b1b; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; background: #fff; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 6px 8px; text-align: right; }}
  th {{ background: #f3f4f6; text-align: center; }}
  td:first-child {{ text-align: left; }}
  td.diag {{ background: #ecfdf5; font-weight: 700; color: #065f46; }}
  td.err {{ background: #fef2f2; font-weight: 700; color: #b91c1c; }}
  td.zero {{ color: #ccc; text-align: center; }}
  td.tot {{ font-weight: 600; background: #f9fafb; }}
  .sheets img {{ max-width: 100%; border-radius: 6px; border: 1px solid #ddd; margin-top: 8px; display: block; }}
  .note {{ font-size: 13px; color: #666; }}
</style></head><body><div class="wrap">
  <h1>Traffic-Sign Model Evaluation Dashboard</h1>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Total Images</div><div class="val">{overall_m['n_images']:,}</div></div>
    <div class="kpi"><div class="lbl">Overall Accuracy</div><div class="val">{overall_m['accuracy'] * 100:.2f}%</div></div>
    <div class="kpi"><div class="lbl">Weighted F1</div><div class="val">{overall_m['weighted_f1']:.4f}</div></div>
    <div class="kpi"><div class="lbl">Macro F1</div><div class="val">{overall_m['macro_f1']:.4f}</div></div>
    <div class="kpi"><div class="lbl">Total Errors</div><div class="val">{overall_m['errors']:,}</div></div>
    <div class="kpi"><div class="lbl">Stage 2 Impact</div><div class="val">+{overall_m['stage2_fixed']} / -{overall_m['stage2_broke']}</div></div>
  </div>
  <div class="grid-2">
    <div class="box"><h3>Hardest Datasets</h3><ul>{worst_li}</ul></div>
    <div class="box"><h3>Most Common Confusions</h3><ul>{pairs_li}</ul></div>
  </div>
  {''.join(suite_sections)}
</div></body></html>"""
    out_path.write_text(doc, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Evaluate model across gtsrb_original_train, outside_tests, and amir_test.")
    ap.add_argument("--model", type=pathlib.Path, default=HERE / "model.joblib")
    ap.add_argument("--images-root", type=pathlib.Path, default=DEFAULT_IMAGES_ROOT)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--suites",
        nargs="+",
        default=["gtsrb_original_train", "outside_tests", "amir_test", "ta_style"],
        choices=["gtsrb_original_train", "outside_tests", "amir_test", "ta_style"],
    )
    ap.add_argument("--jobs", type=int, default=8, help="Parallel threads for image decoding and feature extraction")
    ap.add_argument("--max-pages", type=int, default=2, help="Max error-grid PNG pages per dataset (0 = unlimited)")
    ap.add_argument("--verbose", action="store_true", help="Print every dataset's full confusion matrix in terminal")
    args = ap.parse_args()

    t_start = time.time()
    tee = _TeeStdout(sys.stdout)
    sys.stdout = tee
    print(f"Loading model: {args.model}")
    model = joblib.load(args.model)

    datasets = discover_datasets(args.images_root, args.suites)
    if not datasets:
        sys.exit(f"No datasets found under {args.images_root} for suites {args.suites}")

    # Clear previous output folder so stale images/reports never linger
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Evaluating {len(datasets)} datasets across: {', '.join(args.suites)}\n")

    suite_results = {s: [] for s in args.suites}
    suite_arrays = {s: ([], [], []) for s in args.suites}
    all_true, all_s1, all_pred = [], [], []
    wrong_rows = []
    sheet_map = {}

    for idx, (suite, name, loader, dpath) in enumerate(datasets, 1):
        t0 = time.time()
        paths, y_true = loader(dpath)
        if len(paths) == 0:
            continue

        s1_pred, y_pred = predict_with_stages(model, paths, n_jobs=args.jobs)
        m = compute_metrics(y_true, s1_pred, y_pred)
        elapsed = time.time() - t0

        suite_results[suite].append((name, m))
        suite_arrays[suite][0].append(y_true)
        suite_arrays[suite][1].append(s1_pred)
        suite_arrays[suite][2].append(y_pred)
        all_true.append(y_true)
        all_s1.append(s1_pred)
        all_pred.append(y_pred)

        ds_wrong_items = []
        for p, yt, s1p, yp in zip(paths, y_true, s1_pred, y_pred):
            if yt != yp:
                ds_wrong_items.append((p, int(yt), int(yp)))
                wrong_rows.append(
                    {
                        "suite": suite,
                        "dataset": name,
                        "file_name": p.name,
                        "relative_path": str(p.relative_to(args.images_root)),
                        "true_label": int(yt),
                        "true_name": CLASS_NAMES[int(yt)],
                        "stage1_pred": int(s1p),
                        "pred_label": int(yp),
                        "pred_name": CLASS_NAMES[int(yp)],
                        "stage2_changed": bool(s1p != yp),
                    }
                )

        if ds_wrong_items:
            sheet_map[f"{suite}/{name}"] = save_error_sheets(
                args.out_dir, suite, name, m, ds_wrong_items, max_pages=args.max_pages
            )

        if args.verbose:
            print_dataset_block(suite, name, m, elapsed)
        else:
            tc = m["top_confusion"]
            tc_str = f"{CLASS_SHORT[tc['true']]}->{CLASS_SHORT[tc['pred']]}({tc['count']})" if tc else "none"
            wf1_str = _f1_color(m["weighted_f1"], f"{m['weighted_f1']:.4f}")
            mf1_str = _f1_color(m["macro_f1"], f"{m['macro_f1']:.4f}")
            acc_str = _acc_color(m["accuracy"], f"{m['accuracy'] * 100:6.2f}%")
            s2_str = _s2_color(m["stage2_fixed"], m["stage2_broke"])
            print(
                f"{_c(f'[{idx:2d}/{len(datasets)}]', '36')} {suite}/{name:<34s} "
                f"W-F1 {wf1_str} | M-F1 {mf1_str} | "
                f"Acc {acc_str} | Err {m['errors']:4d}/{m['n_images']:<4d} | "
                f"S2 {s2_str} | Top: {tc_str} {_c(f'({elapsed:.1f}s)', '2')}",
                flush=True,
            )

    suite_aggregates = {}
    for suite in args.suites:
        if not suite_arrays[suite][0]:
            continue
        yt = np.concatenate(suite_arrays[suite][0])
        s1 = np.concatenate(suite_arrays[suite][1])
        yp = np.concatenate(suite_arrays[suite][2])
        suite_aggregates[suite] = compute_metrics(yt, s1, yp)
        print_summary_table(
            f"SUITE SUMMARY: {suite}",
            suite_results[suite] + [(f"TOTAL ({suite})", suite_aggregates[suite])],
        )

    overall_m = compute_metrics(
        np.concatenate(all_true),
        np.concatenate(all_s1),
        np.concatenate(all_pred),
    )
    print_summary_table(
        "OVERALL SUMMARY ACROSS ALL SUITES",
        [(s, suite_aggregates[s]) for s in suite_aggregates] + [("GRAND TOTAL", overall_m)],
    )
    print_weakness_highlights(suite_results, overall_m)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wrong_csv = args.out_dir / "wrong_images.csv"
    with wrong_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "suite",
            "dataset",
            "file_name",
            "relative_path",
            "true_label",
            "true_name",
            "stage1_pred",
            "pred_label",
            "pred_name",
            "stage2_changed",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(wrong_rows)

    summary_json = args.out_dir / "summary.json"
    summary_payload = {
        "model": str(args.model.resolve()),
        "elapsed_seconds": time.time() - t_start,
        "overall": overall_m,
        "suites": {
            s: {
                "aggregate": suite_aggregates[s],
                "datasets": {name: m for name, m in suite_results[s]},
            }
            for s in suite_aggregates
        },
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    report_md = args.out_dir / "report.md"
    write_markdown_report(report_md, suite_results, suite_aggregates, overall_m, wrong_rows)

    dashboard_html = args.out_dir / "dashboard.html"
    write_html_dashboard(dashboard_html, suite_results, suite_aggregates, overall_m, sheet_map)

    summary_txt = args.out_dir / "summary.txt"
    print(f"\nDone in {time.time() - t_start:.1f}s.")
    print(f"  Summary Text:    {summary_txt}")
    print(f"  Open Dashboard:  {dashboard_html}")
    print(f"  Error Grids:     {args.out_dir / 'wrong_sheets'}")
    print(f"  Wrong CSV:       {wrong_csv} ({len(wrong_rows):,} rows)")
    print(f"  Markdown Report: {report_md}")
    print(f"  JSON Summary:    {summary_json}")

    summary_txt.write_text(tee.getvalue(), encoding="utf-8")
    sys.stdout = tee._stream


if __name__ == "__main__":
    main()
