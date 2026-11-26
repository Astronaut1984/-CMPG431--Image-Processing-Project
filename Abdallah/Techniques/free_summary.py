"""
free_summary.py - one table per judge: every family's best settings in the free search (for Codex critique and the PDF).

    py -3.13 -m Techniques.free_summary [folds]        (from Abdallah/; folds = tune (default) | all)

Writes Techniques/free/summary_<folds>.md. Mistakes are summed over the scored folds (5 tuning folds = fold 1 of each split).
s1: "outside pair" = mistakes that are not a Speed 20 <-> 30 swap (judge 2 cannot fix the others).
pair: 20->30 and 30->20 = the two directions of judge-2 mistakes on true Speed 20/30 photos.
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from exploration import common as E  # noqa: E402
from Techniques import free  # noqa: E402

OUT = HERE / "results" / "free"


def load(folds="tune"):
    rows = []
    for p in free.jglob(OUT):
        r = free.jload(p)
        if r.get("folds", "tune") == folds:
            r["file"] = p.name.split(".")[0]
            rows.append(r)
    return rows


def directions(r, y):
    a = b = 0
    for v in r["splits"].values():
        yt, pr = y[np.array(v["photos"])], np.array(v["pred"])
        a += int(np.sum((yt == 0) & (pr == 1)))
        b += int(np.sum((yt == 1) & (pr == 0)))
    return a, b


def setting(r):
    pr = " > ".join(r.get("prep") or []) or "raw"
    pa = ", ".join(f"{k}={v}" for k, v in r["params"].items())
    return f"{r['fs']} | {pr} | policy {r.get('policy', 'A')} | {pa}"


def main():
    folds = sys.argv[1] if len(sys.argv) > 1 else "tune"
    _, y, _, _ = E.photos()
    rows = load(folds)
    lines = [f"# Free search summary ({folds} folds, {len(rows)} settings)", ""]
    for task in ("pair", "s1"):
        T = [r for r in rows if r["task"] == task]
        if not T:
            continue
        fams = {}
        for r in T:
            fams.setdefault(r["family"], []).append(r)
        key = (lambda r: (r["errors"],)) if task == "pair" else (lambda r: (r["outside_pair"], r["errors"]))
        lines += [f"## {'Judge 2 (Speed 20 vs 30, true 20/30 photos)' if task == 'pair' else 'Judge 1 (5 classes)'}", "",
                  "| Family | Settings | Best mistakes | " + ("20->30 / 30->20 | " if task == "pair" else "outside pair | ") +
                  "Best setting | 2nd best | Fit s per fold |", "|---|---:|---:|---:|---|---|---:|"]
        for fam, rs in sorted(fams.items(), key=lambda kv: key(min(kv[1], key=key))):
            rs = sorted(rs, key=key)
            b = rs[0]
            extra = "%d / %d" % directions(b, y) if task == "pair" else str(b["outside_pair"])
            second = f"{rs[1]['errors']}" + ("" if task == "pair" else f" ({rs[1]['outside_pair']})") + f": {setting(rs[1])}" if len(rs) > 1 else "-"
            lines.append(f"| {fam} | {len(rs)} | {b['errors']} | {extra} | {setting(b)} | {second} | "
                         f"{b['fit_seconds'] / max(len(b['splits']), 1):.0f} |")
        lines.append("")
    st = [free.jload(p) for p in free.jglob(HERE / "results" / "stack")]
    st = [s for s in st if s["spec"].get("folds") == folds]
    if st:
        lines += ["## Votes and pipelines (stack.py; weights / combiner fitted on inner scores only)", "",
                  "| Kind | Task | Name | Mistakes | outside pair | 20->30 / 30->20 | Members |", "|---|---|---|---:|---:|---:|---|"]
        for s in sorted(st, key=lambda s: (s["spec"]["kind"], s["spec"].get("task", "pipe"), s["errors"])):
            sp = s["spec"]
            mem = sp.get("members") or ([sp["j1"]] + sp.get("j2", []))
            names = "; ".join(f"{m.get('family', m.get('kind'))}({m.get('fs', '')})" for m in mem)
            lines.append(f"| {sp['kind']} | {sp.get('task', 'full')} | {sp.get('name', '')} | {s['errors']} | {s['outside_pair']} | "
                         f"{s['20->30']} / {s['30->20']} | {names} |")
        lines.append("")
    (HERE / "free" / f"summary_{folds}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    # digest: every setting, grouped by judge and family, one compact line each (for the Codex critique)
    for task in ("pair", "s1"):
        T = [r for r in rows if r["task"] == task]
        if not T:
            continue
        d = [f"# Every {task} setting ({folds} folds): mistakes" + (" [20->30/30->20]" if task == "pair" else " (outside pair)"), ""]
        for fam in sorted({r["family"] for r in T}):
            d.append(f"## {fam}")
            for r in sorted((r for r in T if r["family"] == fam), key=lambda r: r["errors"]):
                ex = "[%d/%d]" % directions(r, y) if task == "pair" else f"({r['outside_pair']})"
                d.append(f"- {r['errors']} {ex} {setting(r)} ({r['fit_seconds'] / max(len(r['splits']), 1):.0f}s/fit)")
            d.append("")
        (HERE / "free" / f"digest_{task}_{folds}.md").write_text("\n".join(d), encoding="utf-8")


if __name__ == "__main__":
    main()
