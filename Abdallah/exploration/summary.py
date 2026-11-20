"""
summary.py - fold-score summary of candidate pipelines on all 43 splits (what CHOICE.md is based on).

    py -3.13 -m exploration.summary --out fold_summary.md "base_mc:digit" "base_mc:digit+anchor" ...

A pipeline is "<stage-1 cache>:<20/30 referee opinions>[|<30-vs-trucks referee opinions>]".
Per split: mistakes on the pool photos (each answered by the fold model that never saw its sign),
weighted F1. Reported: mean per family, mean over all 43 splits, splits better / worse than the
first pipeline (the baseline), mistakes on clean vs damaged photos (research/results/
defect_labels.csv 'clean' column), Speed 20 recall, and the same on the 33 splits never used for
screening (P10 = the screening splits).
"""
import argparse
import csv
import json

import numpy as np

from exploration import common as C
from exploration import full_eval as FE

FAMILIES = ("ali", "locked", "new")


def parse(p):
    s1, _, rest = p.partition(":")
    main_, _, truck = rest.partition("|")
    return s1, [o for o in main_.split("+") if o], [o for o in truck.split("+") if o]


def answers(p, ids):
    s1, ops, tops = parse(p)
    return {sid: FE.predict_split(s1, ops, sid, truck_ops=tops) for sid in ids}


def clean_mask(names):
    lab = {r["file_name"]: r["clean"] == "1" for r in csv.DictReader(open(C.ABD / "research" / "results" / "defect_labels.csv", encoding="utf-8"))}
    return np.array([lab[n] for n in names])


def stats(ans, ids, y, groups, clean, splits):
    per = {}
    for sid in ids:
        a = ans[sid]
        m = a >= 0
        per[sid] = dict(err=int(np.sum(a[m] != y[m])), wf1=C.weighted_f1(y[m], a[m]), n=int(m.sum()),
                        err_clean=int(np.sum((a != y) & m & clean)), n_clean=int(np.sum(m & clean)),
                        err_dam=int(np.sum((a != y) & m & ~clean)), n_dam=int(np.sum(m & ~clean)),
                        s20=float(np.mean(a[m & (y == 0)] == 0)), fam=splits[sid]["family"])
    return per


def official(ids):
    p = C.ABD / "comparison" / "results" / "abdallah_runs.json"
    if not p.exists():
        return {}
    rep = json.loads(p.read_text(encoding="utf-8"))
    return {sid: np.array(rep["splits"][sid]["fold_pred"]) for sid in ids if sid in rep["splits"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pipelines", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--official", action="store_true", help="add the main session's official baseline as a row")
    a = ap.parse_args()
    _, y, groups, names = C.photos()
    clean = clean_mask(names)
    ids = [s["id"] for s in C.all_splits()]
    splits = C.split_by_id(ids)
    unseen = [s for s in ids if s not in C.SCREEN_SETS["P10"]]
    rows = {}
    for p in a.pipelines:
        rows[p] = stats(answers(p, ids), ids, y, groups, clean, splits)
    if a.official:
        off = official(ids)
        if len(off) == len(ids):
            rows["OFFICIAL baseline (train.py recipe, main session)"] = stats(off, ids, y, groups, clean, splits)
    base = a.pipelines[0]
    hdr = ("| Pipeline | Mean mistakes, all 43 | ali (10) | locked (3) | new (30) | 33 splits not used for screening* | Better / worse splits vs base "
           "| Mean weighted F1 | Clean photos: mistakes per 1,000 | Damaged photos: per 1,000 | Speed 20 read correctly |")
    lines = [hdr, "|" + "---|" * 11]
    out = {}
    for p, per in rows.items():
        e = np.array([per[s]["err"] for s in ids])
        fam = {f: np.mean([per[s]["err"] for s in ids if per[s]["fam"] == f]) for f in FAMILIES}
        d = [per[s]["err"] - rows[base][s]["err"] for s in ids]
        ec = sum(per[s]["err_clean"] for s in ids) / sum(per[s]["n_clean"] for s in ids) * 1000
        ed = sum(per[s]["err_dam"] for s in ids) / sum(per[s]["n_dam"] for s in ids) * 1000
        s20 = np.mean([per[s]["s20"] for s in ids])
        lines.append(f"| {p} | {e.mean():.2f} | {fam['ali']:.2f} | {fam['locked']:.2f} | {fam['new']:.2f} | "
                     f"{np.mean([per[s]['err'] for s in unseen]):.2f} | {sum(x < 0 for x in d)} / {sum(x > 0 for x in d)} | "
                     f"{np.mean([per[s]['wf1'] for s in ids]):.5f} | {ec:.2f} | {ed:.2f} | {s20:.1%} |")
        out[p] = per
    md = "\n".join(lines)
    print(md)
    if a.out:
        (C.RESULTS / a.out).write_text(md + "\n", encoding="utf-8")
        (C.RESULTS / a.out).with_suffix(".json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
