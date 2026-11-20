"""metrics_table.py - one table of every evaluation, all metrics computed the same way from each
run's confusion matrix (rows = true sign, columns = answer).

    py -3.13 -m research.metrics_table          (from Abdallah/)

Writes research/results/metrics_table.md. Runs whose result file does not exist yet are skipped.
"""
import json
import pathlib

import numpy as np

RES = pathlib.Path(__file__).resolve().parent / "results"
NAMES = ["Speed 20", "Speed 30", "No trucks", "Priority", "Straight"]


def scores(cm):
    cm = np.asarray(cm, float)
    n, tp = cm.sum(), np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    prec = np.divide(tp, predicted, out=np.zeros(5), where=predicted > 0)
    rec = np.divide(tp, support, out=np.zeros(5), where=support > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(5), where=(prec + rec) > 0)
    pe = (support * predicted).sum() / n ** 2                               # chance agreement
    return {"photos": int(n), "mistakes": int(n - tp.sum()), "accuracy": tp.sum() / n,
            "weighted_f1": float((f1 * support).sum() / n), "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(rec.mean()), "kappa": float((tp.sum() / n - pe) / (1 - pe)),
            "recall": rec, "precision": prec, "f1": f1,
            "20to30": int(cm[0, 1]), "30to20": int(cm[1, 0]), "speed_to_trucks": int(cm[0, 2] + cm[1, 2])}


def runs():
    out = []
    p = RES / "train_holdout_cv.json"
    if p.exists():
        r = json.loads(p.read_text())
        out.append(("Old split: 5 folds pooled (shipped recipe)", r["cross_validation"]["confusion_matrix"]))
        out.append(("Old split: old locked test (47 signs)", r["test"]["confusion_matrix"]))
    for f, label in (("newfolds_baseline", "New folds: today's pipeline (15% crop)"),
                     ("newfolds_crop10", "New folds: 10% crop"), ("newfolds_crop08", "New folds: 8% crop"),
                     ("newfolds_corner", "New folds: 15% crop + corner copies"),
                     ("newfolds_locate", "New folds: corner copies + sign locating")):
        p = RES / f"{f}.json"
        if p.exists():
            for s in json.loads(p.read_text())["shuffles"]:
                out.append((f"{label}, shuffle {s['seed']}", s["confusion_matrix"]))
    for f, label in (("outside_score", "All-photos model"), ("outside_score_corner", "All-photos model + corner copies"),
                     ("outside_score_locate", "All-photos model + corner + locating")):
        p = RES / f"{f}.json"
        if p.exists():
            r = json.loads(p.read_text())
            for s in ("clean", "damaged"):
                out.append((f"{label}: OUTSIDE test, {s}", r[s]["confusion_matrix"]))
    return out


def main():
    rows = [(name, scores(cm)) for name, cm in runs()]
    md = ["# Every evaluation in one table", "",
          "All numbers computed the same way from each run's confusion matrix. Higher is better except mistakes.",
          "- **Weighted F1**: the grader's score; each class's F1 weighted by its number of photos.",
          "- **Macro F1**: every class counts the same, so Speed 20 (few photos) weighs as much as Speed 30.",
          "- **Balanced accuracy**: the average of the 5 per-class recalls.",
          "- **Kappa**: agreement beyond chance (1 = perfect).", "",
          "## Overall", "",
          "| Run | Photos | Mistakes | Accuracy | Weighted F1 | Macro F1 | Balanced acc. | Kappa | 20→30 | 30→20 | Speed→trucks |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n, s in rows:
        md.append(f"| {n} | {s['photos']:,} | {s['mistakes']} | {s['accuracy']:.2%} | {s['weighted_f1']:.4f} | "
                  f"{s['macro_f1']:.4f} | {s['balanced_accuracy']:.2%} | {s['kappa']:.4f} | {s['20to30']} | {s['30to20']} | "
                  f"{s['speed_to_trucks']} |")
    for key, title in (("recall", "Recall per class (share of each sign recognised)"),
                       ("precision", "Precision per class (share of answers that were right)"),
                       ("f1", "F1 per class")):
        md += ["", f"## {title}", "", "| Run | " + " | ".join(NAMES) + " |", "|---|" + "---:|" * 5]
        md += [f"| {n} | " + " | ".join(f"{v:.1%}" if key != "f1" else f"{v:.3f}" for v in s[key]) + " |" for n, s in rows]
    (RES / "metrics_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:14 + len(rows)]))


if __name__ == "__main__":
    main()
