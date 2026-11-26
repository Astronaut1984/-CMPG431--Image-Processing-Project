"""
choose.py - rank the full-pipeline candidates by FOLD scores only and write FINALISTS.md (before any test is scored).

    py -3.13 -m Techniques.choose            (from Abdallah/)

Rule (fixed before any test was scored): rank by mean fold mistakes over the 5 splits; tie-break by mean fold
macro F1. Simplicity: among candidates within 1.0 mistake per split of the best, the one with the fewest added parts
wins (parts = changes from the shipped pipeline; see parts()). Finalists = the winner + the next 2 by mean (max 3),
plus the shipped pipeline as reference. Codex review (codex/opinion3.md) asked for the simplicity rule to be applied in code.
"""
import json
import pathlib
import time

import numpy as np
from sklearn.metrics import f1_score

HERE = pathlib.Path(__file__).resolve().parent
FULL = HERE / "results" / "full"


def parts(cfg, base):
    n = (cfg["s1_recipe"] != base["s1_recipe"]) + (cfg["s1_model"] != base["s1_model"])
    n += ("anchor_feat" in cfg["s2_feats"]) + bool(cfg.get("templates")) + (cfg["s2_model"] != base["s2_model"])
    return int(n) - (cfg.get("combiner") == "specialist")


def fold_table():
    y = np.array(json.loads((HERE.parent / "comparison" / "results" / "abdallah_runs.json").read_text())["photos"]["labels"])
    rows = []
    for p in sorted(FULL.glob("*.json")):
        r = json.loads(p.read_text())
        if len(r["splits"]) < 5:
            continue
        errs, mf1, wf1 = [], [], []
        for sid, v in r["splits"].items():
            pr, fo = np.array(v["fold_pred"]), np.array(v["fold_of_photo"])
            m = fo > 0
            errs.append(int((pr[m] != y[m]).sum()))
            mf1.append(f1_score(y[m], pr[m], average="macro"))
            wf1.append(f1_score(y[m], pr[m], average="weighted"))
        rows.append({"name": p.stem, "about": r["config"].get("about", ""), "errors": errs, "config": r["config"], "mean": float(np.mean(errs)),
                     "macro_f1": float(np.mean(mf1)), "weighted_f1": float(np.mean(wf1))})
    return sorted(rows, key=lambda r: (r["mean"], -r["macro_f1"]))


def main():
    t = fold_table()
    base = next(r for r in t if r["name"] == "shipped")
    cands = [r for r in t if r["name"] != "shipped"]
    for r in t:
        r["parts"] = parts(r["config"], base["config"])
    near = [r for r in cands if r["mean"] <= cands[0]["mean"] + 1.0]
    win = min(near, key=lambda r: (r["parts"], r["mean"], -r["macro_f1"]))
    lines = [f"# FINALISTS (written {time.strftime('%Y-%m-%d %H:%M')} local time, from fold scores only)", "",
             "No candidate has been scored on any split test or on the outside test before this file.", "",
             "| Candidate | Added parts | Mistakes per split (5 splits) | Mean | Macro F1 | Weighted F1 | Better than shipped on |",
             "|---|---:|---|---:|---:|---:|---:|"]
    for r in t:
        better = sum(a < b for a, b in zip(r["errors"], base["errors"]))
        lines.append(f"| {r['name']} | {r['parts']} | {' / '.join(map(str, r['errors']))} | {r['mean']:.1f} | {r['macro_f1']:.4f} | "
                     f"{r['weighted_f1']:.4f} | {better} of 5 |")
    fin = [win["name"]] + [r["name"] for r in cands if r is not win][:2]
    lines += ["", f"Best mean: {cands[0]['name']} ({cands[0]['mean']:.1f}). Within 1.0 of it: {', '.join(r['name'] for r in near)}.",
              f"**Winner (frozen now, before any test score): {win['name']}** ({win['mean']:.1f} vs {base['mean']:.1f} mistakes per split, {win['parts']} added parts).",
              f"Finalists scored once on the 5 split tests and the outside test: {', '.join(fin)}; reference: shipped.",
              "The split tests are NOT fully independent: every test sign of each split is in the folds of the other 4 chosen splits "
              "(checked: 223 of 223). Only the outside test is untouched by this search."]
    (HERE / "FINALISTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "results" / "choice.json").write_text(json.dumps({"winner": win["name"], "finalists": fin,
                                                              "written": time.strftime("%Y-%m-%d %H:%M")}))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
