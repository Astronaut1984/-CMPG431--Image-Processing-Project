"""
choose.py - apply RULE.md to the fold scores of every candidate run on all 43 splits; write CHOICE.md.

    py -3.13 -m exploration.choose          (from Abdallah/)

Uses fold scores only. Writes exploration/CHOICE.md, results/fold_final.{md,json} and results/choice.json.
"""
import json
import subprocess
import time

import numpy as np

from exploration import common as C

BASELINE = "base_mc:digit"
CANDIDATES = [
    "base_mc:digit+anchor", "base_mc:anchor", "base_mc:digit+anchor+templates", "base_mc:digit+anchor+blackhat",
    "base_mc:digit+anchor+struct", "base_mc:digit+anchor+templates+blackhat", "base_mc:digit+anchor+templates+blackhat+struct",
    "base_mc:digit|digit12", "base_mc:digit+anchor+templates|digit12",
    "ring_mc:digit", "ring_mc:digit+anchor", "ring_mc:digit+anchor+templates", "ring_mc:digit+anchor+templates|digit12",
    "ring_anc_mc:digit", "ring_anc_mc:digit+anchor", "ring_anc_mc:digit+anchor+templates",
]


def parts(p):
    s1, _, rest = p.partition(":")
    main_, _, truck = rest.partition("|")
    n = 1 + len([o for o in main_.split("+") if o]) + len([o for o in truck.split("+") if o])
    return n + (1 if s1.startswith("ring") else 0) + (1 if s1.startswith("ring_anc") else 0)


def main():
    rows = [BASELINE] + CANDIDATES
    subprocess.run(["py", "-3.13", "-m", "exploration.summary", "--official", "--out", "fold_final.md"] + rows, check=True,
                   cwd=C.ABD)
    fold = json.loads((C.RESULTS / "fold_final.json").read_text(encoding="utf-8"))
    ids = [s["id"] for s in C.all_splits()]
    mean = {p: np.mean([fold[p][s]["err"] for s in ids]) for p in rows}
    better = {p: sum(fold[p][s]["err"] < fold[BASELINE][s]["err"] for s in ids) for p in rows}
    eligible = [p for p in CANDIDATES if better[p] >= 35]
    best = min(eligible, key=lambda p: mean[p])
    near = [p for p in eligible if mean[p] <= mean[best] + 0.5]
    winner = min(near, key=lambda p: (parts(p), mean[p]))
    stamp = time.strftime("%Y-%m-%d %H:%M")
    lines = [f"# CHOICE (written {stamp} local time, from fold scores only)", "",
             "No candidate has been scored on any test or on the outside test before this file. (Some of the BASELINE's",
             "own test scores were visible in the main session's run log while I checked its progress; they cannot",
             "favour any candidate.)", "",
             "Rule: RULE.md (written 18:15, before the last candidates were scored).", "",
             f"Baseline (in-run, today's pipeline): {mean[BASELINE]:.2f} mean fold mistakes per split.", "",
             "| Candidate | Parts | Mean mistakes per split | Splits better than baseline (of 43) |", "|---|---:|---:|---:|"]
    for p in sorted(CANDIDATES, key=lambda p: mean[p]):
        lines.append(f"| {p} | {parts(p)} | {mean[p]:.2f} | {better[p]} |")
    lines += ["", f"Best: {best} ({mean[best]:.2f}). Within 0.5 of it: {', '.join(near)}.",
              f"**Winner: {winner}** ({mean[winner]:.2f} vs {mean[BASELINE]:.2f}, better on {better[winner]} of 43 splits).", ""]
    finalists = [winner]
    for p in ("ring_mc:digit+anchor+templates", "base_mc:digit+anchor+templates", "base_mc:digit+anchor", "ring_mc:digit"):
        if p not in finalists and len(finalists) < 5:
            finalists.append(p)
    lines += ["Finalists scored once on the 21 tests and the outside test (max 5), plus the baseline as reference:"]
    lines += [f"{i + 1}. {p}" for i, p in enumerate(finalists)]
    lines += [f"- reference: {BASELINE}", "",
              "Test-time grouping (grouping.local_vote, k=5, unsure < 0.8, agree > 0.7, frozen at 18:00 on ali_01/ali_02)",
              "is applied as an ADD-ON to each finalist and reported separately; it is never the winner (RULE.md item 5)."]
    (C.HERE / "CHOICE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (C.RESULTS / "choice.json").write_text(json.dumps({"written": stamp, "winner": winner, "finalists": finalists,
                                                       "baseline": BASELINE, "fold_rows": rows,
                                                       "means": mean, "better": better}, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
